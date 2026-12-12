from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from typing import Any, AsyncGenerator, Dict, List, Optional, Tuple

import httpx

from app.config import settings

logger = logging.getLogger(__name__)


MODEL_PROFILES: List[Dict[str, Any]] = [
    {
        "id": "nvidia/nemotron-3.5-super-vl:free",
        "name": "Nemotron 3.5 Super VL",
        "params": "120B Total / 12B Active MoE",
        "context": 1000000,
        "structured_outputs": True,
        "role": "Primary Default",
        "verdict": "Chosen",
        "reason": (
            "1M context window and structured_outputs support; reasoning tokens excluded during JSON extraction."
        ),
    },
    {
        "id": "google/gemma-4-26b-a4b-it:free",
        "name": "Google Gemma 4 26B A4B",
        "params": "26B Total / 4B Active MoE",
        "context": 262144,
        "structured_outputs": True,
        "role": "Fallback #1",
        "verdict": "Fallback",
        "reason": (
            "Fast 26B-A4B MoE instruction model with 262K context window and native response_format JSON support."
        ),
    },
    {
        "id": "openrouter/free",
        "name": "OpenRouter Auto Free Router",
        "params": "Auto",
        "context": 128000,
        "structured_outputs": True,
        "role": "Fallback #2",
        "verdict": "Fallback",
        "reason": (
            "Automatic free-tier router when upstream providers hit temporary 429 rate limits."
        ),
    },
    {
        "id": "google/gemma-4-31b-it:free",
        "name": "Gemma 4 31B Instruct",
        "params": "30.7B Dense",
        "context": 262144,
        "structured_outputs": True,
        "role": "Optional Alternative",
        "verdict": "Not Default",
        "reason": (
            "31B dense instruction model sharing the Google AI Studio free-tier rate-limit pool."
        ),
    },
]


def _repair_truncated_json(raw: str) -> Optional[Dict[str, Any]]:
    """Recover complete items when an LLM JSON object is truncated mid-output."""
    start = raw.find("{")
    if start == -1:
        return None
    snippet = raw[start:]
    in_str = False
    escape = False
    stack: List[str] = []
    last_good: Optional[Tuple[int, List[str]]] = None

    for idx, ch in enumerate(snippet):
        if escape:
            escape = False
            continue
        if in_str:
            if ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch in "{[":
            stack.append(ch)
        elif ch == "}" and stack and stack[-1] == "{":
            stack.pop()
            if len(stack) <= 2:
                last_good = (idx, list(stack))
        elif ch == "]" and stack and stack[-1] == "[":
            stack.pop()

    if not last_good:
        return None
    cut_idx, open_stack = last_good
    closers = "".join("}" if c == "{" else "]" for c in reversed(open_stack))
    candidate = re.sub(r",\s*([}\]])", r"\1", snippet[: cut_idx + 1] + closers)
    try:
        parsed = json.loads(candidate)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


def _extract_json_block(text: str) -> Optional[Dict[str, Any]]:
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL)
    if fence:
        cleaned = fence.group(1)
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        # Remove trailing commas before closing brackets
        repaired = re.sub(r",\s*([}\]])", r"\1", cleaned)
        try:
            parsed = json.loads(repaired)
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            return _repair_truncated_json(text.strip())


def _normalize_kg_payload(parsed: Optional[Dict[str, Any]]) -> Dict[str, List[Dict[str, str]]]:
    """Unwrap alternate KG keys and validate entities/relations per item."""
    if not isinstance(parsed, dict):
        return {"entities": [], "relations": []}

    root: Dict[str, Any] = parsed
    for wrapper in ("knowledge_graph", "graph", "data", "result"):
        if isinstance(root.get(wrapper), dict):
            root = root[wrapper]
            break

    raw_entities = root.get("entities") or root.get("nodes") or []
    raw_relations = root.get("relations") or root.get("relationships") or root.get("edges") or []

    entities: List[Dict[str, str]] = []
    if isinstance(raw_entities, list):
        for item in raw_entities:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name") or item.get("entity") or item.get("title") or "").strip()
            if len(name) < 2:
                continue
            etype = str(item.get("type") or item.get("category") or "Concept").strip() or "Concept"
            desc = str(item.get("description") or item.get("summary") or "").strip()
            entities.append({"name": name, "type": etype, "description": desc})

    relations: List[Dict[str, str]] = []
    if isinstance(raw_relations, list):
        for item in raw_relations:
            if not isinstance(item, dict):
                continue
            src = str(item.get("source") or item.get("from") or item.get("head") or "").strip()
            tgt = str(item.get("target") or item.get("to") or item.get("tail") or "").strip()
            rel = str(item.get("relation") or item.get("predicate") or item.get("type") or "RELATED_TO").strip()
            rel = re.sub(r"[^A-Z0-9_]+", "_", rel.upper()).strip("_") or "RELATED_TO"
            if len(src) < 2 or len(tgt) < 2 or src.lower() == tgt.lower():
                continue
            desc = str(item.get("description") or item.get("context") or "").strip()
            relations.append({"source": src, "relation": rel, "target": tgt, "description": desc})

    return {"entities": entities, "relations": relations}


class OpenRouterClient:
    _KEY_STATUS_TTL_SECONDS = 60.0
    _DEAD_MODEL_COOLDOWN_SECONDS = 24 * 3600.0

    def __init__(self) -> None:
        self._cooldown_until: Dict[str, float] = {}
        self._last_api_key: str = ""
        self._key_status_cache: Optional[Tuple[float, str, Dict[str, Any]]] = None

    def reset_cooldowns(self) -> None:
        self._cooldown_until.clear()
        self._key_status_cache = None

    def _sync_key_state(self) -> None:
        key = (settings.openrouter_api_key or "").strip()
        if key != self._last_api_key:
            self._cooldown_until.clear()
            self._key_status_cache = None
            self._last_api_key = key

    def _available_models(self, chain: List[str]) -> List[str]:
        self._sync_key_state()
        now = time.monotonic()
        ready = [m for m in chain if self._cooldown_until.get(m, 0.0) <= now]
        if ready:
            return ready
        # If every model is in short-term 429 cooldown, still allow non-404 models sorted by earliest expiry
        non_dead = [
            m for m in chain if (self._cooldown_until.get(m, 0.0) - now) <= 3600.0
        ]
        if non_dead:
            return sorted(non_dead, key=lambda m: self._cooldown_until.get(m, 0.0))
        return chain

    def _mark_failed(self, model_id: str, status_code: int, headers: Optional[httpx.Headers] = None) -> None:
        now = time.monotonic()
        if status_code == 404:
            self._cooldown_until[model_id] = now + self._DEAD_MODEL_COOLDOWN_SECONDS
        elif status_code == 429:
            retry_after = self._retry_after_seconds(headers) if headers is not None else 0.0
            cooldown = float(getattr(settings, "openrouter_rate_limit_cooldown_seconds", 600))
            self._cooldown_until[model_id] = now + max(retry_after, cooldown)
    @staticmethod
    def _is_key_configured() -> bool:
        settings.reload_if_env_changed()
        key = (settings.openrouter_api_key or "").strip()
        if not key:
            return False
        lowered = key.lower()
        if lowered.startswith("your_") or "placeholder" in lowered or key == "changeme":
            return False
        return True

    @staticmethod
    def _extract_error_detail(status_code: int, body_text: str) -> str:
        msg = ""
        try:
            parsed = json.loads(body_text)
            if isinstance(parsed, dict):
                err = parsed.get("error")
                if isinstance(err, dict):
                    msg = str(err.get("message") or "")
                elif isinstance(err, str):
                    msg = err
        except Exception:
            pass
        detail = (msg or body_text[:200]).strip()
        # Never echo any key material
        if settings.openrouter_api_key and settings.openrouter_api_key in detail:
            detail = detail.replace(settings.openrouter_api_key, "[REDACTED]")
        return detail or f"HTTP {status_code}"

    def _headers(self) -> Dict[str, str]:
        settings.reload_if_env_changed()
        return {
            "Authorization": f"Bearer {settings.openrouter_api_key.strip()}",
            "Content-Type": "application/json",
            "HTTP-Referer": "http://localhost:8000",
            "X-Title": "KnowledgeMesh GraphRAG Studio",
        }

    def _model_chain(self, preferred: Optional[str] = None) -> List[str]:
        settings.reload_if_env_changed()
        chain: List[str] = []
        for m in [preferred or settings.openrouter_model, *settings.fallback_model_list]:
            if m and m not in chain:
                chain.append(m)
        return chain

    @staticmethod
    def _is_free_model(model_id: str) -> bool:
        return model_id.endswith(":free") or model_id == "openrouter/free"

    @staticmethod
    def _is_daily_free_quota_error(status_code: int, detail: str) -> bool:
        if status_code != 429:
            return False
        low = detail.lower()
        return "free-models-per-day" in low or "free_daily_limit" in low

    @staticmethod
    def _retry_after_seconds(headers: httpx.Headers) -> float:
        raw = headers.get("retry-after") or headers.get("Retry-After")
        if not raw:
            return 0.0
        try:
            return min(max(float(raw.strip()), 0.0), 300.0)
        except ValueError:
            return 0.0

    @staticmethod
    def _reasoning_payload(candidate: str, json_mode: bool = False) -> Dict[str, Any]:
        if "ernie" in candidate or "lightning" in candidate or "super-vl" in candidate:
            return {"enabled": False}
        if json_mode:
            return {"effort": "none", "exclude": True}
        return {"effort": "low", "exclude": True}

    async def chat_complete(
        self,
        messages: List[Dict[str, str]],
        model: Optional[str] = None,
        temperature: float = 0.2,
        max_tokens: int = 3500,
        json_mode: bool = False,
        purpose: str = "answer",
    ) -> Tuple[str, str]:
        """Returns (content, model_used) with automatic fallback across OpenRouter models."""
        if not self._is_key_configured():
            raise RuntimeError("OpenRouter API key is not configured in .env (set OPENROUTER_API_KEY).")

        chain = self._available_models(self._model_chain(model))
        errors: List[str] = []
        daily_free_exhausted = False
        fallback_count = 0

        async with httpx.AsyncClient(timeout=25.0) as client:
            for candidate in chain:
                if daily_free_exhausted and self._is_free_model(candidate):
                    continue

                payload: Dict[str, Any] = {
                    "model": candidate,
                    "messages": messages,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                    "reasoning": self._reasoning_payload(candidate, json_mode=json_mode),
                }
                if json_mode:
                    payload["response_format"] = {"type": "json_object"}

                t_call = time.perf_counter()
                try:
                    resp = await client.post(
                        f"{settings.openrouter_base_url}/chat/completions",
                        headers=self._headers(),
                        json=payload,
                    )
                    if resp.status_code == 400 and json_mode and "response_format" in payload:
                        detail = self._extract_error_detail(resp.status_code, resp.text)
                        if "response_format" in detail.lower() or "json_object" in detail.lower():
                            payload.pop("response_format", None)
                            resp = await client.post(
                                f"{settings.openrouter_base_url}/chat/completions",
                                headers=self._headers(),
                                json=payload,
                            )
                    if resp.status_code in (401, 402, 403):
                        detail = self._extract_error_detail(resp.status_code, resp.text)
                        if resp.status_code == 402:
                            raise RuntimeError(f"OpenRouter insufficient credits (HTTP 402): {detail}")
                        raise RuntimeError(
                            f"OpenRouter authentication failed (HTTP {resp.status_code}): {detail}"
                        )
                    if resp.status_code != 200:
                        detail = self._extract_error_detail(resp.status_code, resp.text)
                        err_entry = f"{candidate} HTTP {resp.status_code}: {detail}"
                        errors.append(err_entry)
                        logger.warning("OpenRouter fallback triggered: %s", err_entry)
                        fallback_count += 1
                        if self._is_daily_free_quota_error(resp.status_code, detail):
                            daily_free_exhausted = True
                            continue
                        if resp.status_code in (404, 429):
                            self._mark_failed(candidate, resp.status_code, resp.headers)
                        continue
                    data = resp.json()
                    choice = data["choices"][0]
                    msg = choice["message"]
                    content = (msg.get("content") or "").strip()
                    if not content:
                        finish_reason = choice.get("finish_reason")
                        err_entry = f"{candidate} returned empty content (finish_reason={finish_reason})"
                        errors.append(err_entry)
                        logger.warning("OpenRouter fallback triggered: %s", err_entry)
                        fallback_count += 1
                        continue
                    used_model = data.get("model", candidate)
                    usage = data.get("usage") or {}
                    duration_ms = (time.perf_counter() - t_call) * 1000.0
                    logger.info(
                        "LLM completed model=%s purpose=%s duration_ms=%.1f prompt_tokens=%s completion_tokens=%s fallback_count=%d",
                        used_model,
                        purpose,
                        duration_ms,
                        usage.get("prompt_tokens"),
                        usage.get("completion_tokens"),
                        fallback_count,
                    )
                    return content, used_model
                except RuntimeError:
                    raise
                except httpx.TimeoutException:
                    err_entry = f"{candidate}: Request timed out"
                    errors.append(err_entry)
                    logger.warning("OpenRouter request timed out: %s", err_entry)
                    fallback_count += 1
                except Exception as exc:
                    err_entry = f"{candidate}: {exc}"
                    errors.append(err_entry)
                    logger.warning("OpenRouter request failed: %s", err_entry)
                    fallback_count += 1

        summary = "; ".join(errors) if errors else "No candidate models configured"
        raise RuntimeError(f"All OpenRouter models failed ({summary})")

    async def stream_chat(
        self,
        messages: List[Dict[str, str]],
        model: Optional[str] = None,
        temperature: float = 0.25,
        max_tokens: int = 3500,
        purpose: str = "stream",
    ) -> AsyncGenerator[Dict[str, str], None]:
        """Streams delta tokens with automatic fallback if primary fails before first token."""
        if not self._is_key_configured():
            raise RuntimeError("OpenRouter API key is not configured in .env (set OPENROUTER_API_KEY).")

        chain = self._available_models(self._model_chain(model))
        errors: List[str] = []
        daily_free_exhausted = False
        fallback_count = 0

        async with httpx.AsyncClient(timeout=45.0) as client:
            for candidate in chain:
                if daily_free_exhausted and self._is_free_model(candidate):
                    continue

                payload: Dict[str, Any] = {
                    "model": candidate,
                    "messages": messages,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                    "stream": True,
                    "reasoning": self._reasoning_payload(candidate, json_mode=False),
                }

                t_call = time.perf_counter()
                try:
                    async with client.stream(
                        "POST",
                        f"{settings.openrouter_base_url}/chat/completions",
                        headers=self._headers(),
                        json=payload,
                    ) as resp:
                        if resp.status_code in (401, 402, 403):
                            body_text = (await resp.aread()).decode(errors="ignore")
                            detail = self._extract_error_detail(resp.status_code, body_text)
                            if resp.status_code == 402:
                                raise RuntimeError(f"OpenRouter insufficient credits (HTTP 402): {detail}")
                            raise RuntimeError(
                                f"OpenRouter authentication failed (HTTP {resp.status_code}): {detail}"
                            )
                        if resp.status_code != 200:
                            body_text = (await resp.aread()).decode(errors="ignore")
                            detail = self._extract_error_detail(resp.status_code, body_text)
                            err_entry = f"{candidate} HTTP {resp.status_code}: {detail}"
                            errors.append(err_entry)
                            logger.warning("Stream fallback: %s", err_entry)
                            fallback_count += 1
                            if self._is_daily_free_quota_error(resp.status_code, detail):
                                daily_free_exhausted = True
                                continue
                            if resp.status_code in (404, 429):
                                self._mark_failed(candidate, resp.status_code, resp.headers)
                            continue

                        yielded_any = False
                        stream_err: Optional[str] = None
                        used_model = candidate
                        prompt_tokens: Optional[int] = None
                        completion_tokens: Optional[int] = None
                        async for line in resp.aiter_lines():
                            if not line.startswith("data: "):
                                continue
                            raw = line[6:].strip()
                            if raw == "[DONE]":
                                break
                            try:
                                chunk = json.loads(raw)
                            except Exception:
                                continue
                            if isinstance(chunk, dict) and chunk.get("usage"):
                                u = chunk["usage"]
                                if isinstance(u, dict):
                                    prompt_tokens = u.get("prompt_tokens", prompt_tokens)
                                    completion_tokens = u.get("completion_tokens", completion_tokens)
                            if isinstance(chunk, dict) and chunk.get("error"):
                                err_obj = chunk["error"]
                                msg = err_obj.get("message") if isinstance(err_obj, dict) else str(err_obj)
                                stream_err = f"{candidate} stream error: {msg}"
                                break
                            try:
                                used_model = chunk.get("model", used_model)
                                delta = chunk["choices"][0].get("delta", {})
                                text = delta.get("content") or ""
                                if text:
                                    if not yielded_any:
                                        yield {"type": "model", "model": used_model}
                                        yielded_any = True
                                    yield {"type": "token", "text": text}
                            except Exception:
                                continue

                        if stream_err and yielded_any:
                            raise RuntimeError(stream_err)
                        if yielded_any:
                            duration_ms = (time.perf_counter() - t_call) * 1000.0
                            logger.info(
                                "LLM completed model=%s purpose=%s duration_ms=%.1f prompt_tokens=%s completion_tokens=%s fallback_count=%d",
                                used_model,
                                purpose,
                                duration_ms,
                                prompt_tokens,
                                completion_tokens,
                                fallback_count,
                            )
                            return
                        err_entry = stream_err or f"{candidate} streamed 0 tokens"
                        errors.append(err_entry)
                        logger.warning("Stream fallback: %s", err_entry)
                        fallback_count += 1
                except RuntimeError:
                    raise
                except httpx.TimeoutException:
                    err_entry = f"{candidate}: Stream request timed out"
                    errors.append(err_entry)
                    logger.warning("Stream timeout: %s", err_entry)
                    fallback_count += 1
                except Exception as exc:
                    err_entry = f"{candidate}: {exc}"
                    errors.append(err_entry)
                    logger.warning("Stream error: %s", err_entry)
                    fallback_count += 1

        summary = "; ".join(errors) if errors else "No streaming models configured"
        raise RuntimeError(f"All streaming models failed ({summary})")

    async def extract_knowledge_graph(self, text_batch: str, doc_title: str) -> Tuple[Dict[str, Any], str]:
        """Extracts typed entities & directional relationships from a document batch as strict JSON."""
        system = (
            "You are a precision Knowledge Graph Extraction engine for Neo4j. "
            "Extract at most 15 canonical entities and 20 directional semantic relationships from the text. "
            "Use concise, normalized entity names (avoid generic pronouns) and 1-sentence descriptions. "
            "Allowed entity types: Technology, Concept, Organization, Person, Model, Algorithm, System, Metric, Dataset, Location, Event. "
            "Relationship types MUST be UPPER_SNAKE_CASE verbs (e.g. USES, POWERS, DEPENDS_ON, CREATED_BY, CONNECTS_TO, IMPROVES, PART_OF, COMPARED_WITH). "
            "Return ONLY valid JSON with keys 'entities' and 'relations'."
        )
        user = (
            f"Document Title: {doc_title}\n\n"
            f"Text:\n{text_batch[:7500]}\n\n"
            "Output JSON format:\n"
            '{"entities": [{"name": "...", "type": "...", "description": "1-sentence role"}], '
            '"relations": [{"source": "...", "relation": "UPPER_SNAKE_CASE", "target": "...", "description": "brief context"}]}'
        )
        content, model_used = await self.chat_complete(
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=0.1,
            max_tokens=3000,
            json_mode=True,
            purpose="kg_extraction",
        )
        parsed = _extract_json_block(content)
        normalized = _normalize_kg_payload(parsed)
        if len(normalized["entities"]) == 0:
            logger.warning(
                "KG JSON extraction from %s returned no entities (raw preview: %.180r)",
                model_used,
                content,
            )
            if len(text_batch.strip()) >= 60:
                raise RuntimeError(f"{model_used} returned empty or invalid KG JSON.")
            return {"entities": [], "relations": []}, model_used
        return normalized, model_used

    async def get_key_status(self) -> Dict[str, Any]:
        if not self._is_key_configured():
            return {
                "configured": False,
                "valid": False,
                "error": "OPENROUTER_API_KEY is not configured in .env.",
            }
        key = settings.openrouter_api_key.strip()
        now = time.monotonic()
        if (
            self._key_status_cache is not None
            and self._key_status_cache[1] == key
            and (now - self._key_status_cache[0]) < self._KEY_STATUS_TTL_SECONDS
        ):
            return dict(self._key_status_cache[2])
        try:
            async with httpx.AsyncClient(timeout=6.0) as client:
                resp = await client.get(
                    f"{settings.openrouter_base_url}/key",
                    headers={"Authorization": f"Bearer {key}"},
                )
                if resp.status_code != 200:
                    detail = self._extract_error_detail(resp.status_code, resp.text)
                    return {
                        "configured": True,
                        "valid": False,
                        "error": f"HTTP {resp.status_code}: {detail}",
                    }
                raw_data = resp.json().get("data", {})
                safe_fields = {
                    k: raw_data[k]
                    for k in ("is_free_tier", "limit", "usage", "limit_remaining", "free_model_daily_requests")
                    if k in raw_data
                }
                result = {"configured": True, "valid": True, **safe_fields}
                self._key_status_cache = (now, key, result)
                return dict(result)
        except Exception as exc:
            return {"configured": True, "valid": False, "error": str(exc)}


llm_client = OpenRouterClient()