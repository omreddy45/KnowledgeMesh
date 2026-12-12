from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Set
from dotenv import dotenv_values
from pydantic import PrivateAttr
from pydantic_settings import BaseSettings, SettingsConfigDict


ROOT_DIR = Path(__file__).resolve().parents[2]
ENV_FILE = ROOT_DIR / ".env"


_PERSISTED_SAFE_FIELDS: Set[str] = {
    "openrouter_model",
    "embedding_provider",
    "neo4j_uri",
    "neo4j_user",
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(ENV_FILE),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    openrouter_api_key: str = ""
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    openrouter_model: str = "nvidia/nemotron-3.5-super-vl:free"
    openrouter_fallback_models: str = (
        "google/gemma-4-26b-a4b-it:free,"
        "openrouter/free"
    )
    openrouter_rate_limit_cooldown_seconds: int = 600

    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = "nexusgraph123"
    neo4j_database: Optional[str] = None

    embedding_provider: str = "local"  # "local" or "openrouter"
    local_embedding_model: str = "BAAI/bge-small-en-v1.5"
    openrouter_embedding_model: str = "nvidia/nemotron-3.5-embed-8b:free"

    data_dir: str = str(ROOT_DIR / "data")

    _env_mtime: Optional[float] = PrivateAttr(default=None)
    _runtime_overrides: Set[str] = PrivateAttr(default_factory=set)
    _persisted_overrides: Set[str] = PrivateAttr(default_factory=set)

    def model_post_init(self, __context) -> None:
        self.openrouter_api_key = self._clean_secret(self.openrouter_api_key)
        if ENV_FILE.exists():
            self._env_mtime = ENV_FILE.stat().st_mtime
        self.load_persisted_config()

    @property
    def runtime_config_path(self) -> Path:
        return self.data_path / "runtime_config.json"

    def load_persisted_config(self, config_path: Optional[Path] = None) -> Dict[str, str]:
        """Load non-secret runtime preferences persisted cleanly outside .env."""
        path = config_path or self.runtime_config_path
        if not path.exists():
            return {}
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return {}
        if not isinstance(raw, dict):
            return {}

        applied: Dict[str, str] = {}
        for key, val in raw.items():
            if key not in _PERSISTED_SAFE_FIELDS or not isinstance(val, str) or not val.strip():
                continue
            cleaned = val.strip()
            if key == "embedding_provider" and cleaned not in ("local", "openrouter"):
                continue
            setattr(self, key, cleaned)
            self._persisted_overrides.add(key)
            applied[key] = cleaned
        return applied

    def persist_non_secret_updates(
        self, updates: Dict[str, str], config_path: Optional[Path] = None
    ) -> List[str]:
        """Persist validated non-secret settings to runtime_config.json. Never writes secrets."""
        path = config_path or self.runtime_config_path
        existing: Dict[str, str] = {}
        if path.exists():
            try:
                loaded = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    existing = {
                        k: str(v).strip()
                        for k, v in loaded.items()
                        if k in _PERSISTED_SAFE_FIELDS and isinstance(v, str) and v.strip()
                    }
            except Exception:
                existing = {}

        written: List[str] = []
        for k, v in updates.items():
            if k not in _PERSISTED_SAFE_FIELDS:
                continue
            cleaned = str(v).strip()
            if cleaned:
                existing[k] = cleaned
                self._persisted_overrides.add(k)
                written.append(k)

        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
        return sorted(existing.keys())

    def config_source_metadata(self) -> Dict[str, Any]:
        persisted = sorted(self._persisted_overrides)
        session_only = sorted(self._runtime_overrides - self._persisted_overrides)
        return {
            "persisted_fields": persisted,
            "runtime_only_fields": session_only,
            "persisted_file": str(self.runtime_config_path.name),
            "secrets_policy": "API keys and Neo4j passwords are kept in .env or session memory only; never persisted to JSON.",
        }

    @staticmethod
    def _clean_secret(val: Optional[str]) -> str:
        return (val or "").strip().strip('"').strip("'").strip()

    def mark_override(self, field_name: str) -> None:
        self._runtime_overrides.add(field_name)

    def reload_if_env_changed(self) -> bool:
        """Reload credentials/model config from root .env whenever the file changes on disk."""
        if not ENV_FILE.exists():
            return False
        try:
            mtime = ENV_FILE.stat().st_mtime
        except OSError:
            return False

        if self._env_mtime is not None and mtime == self._env_mtime:
            return False

        vals = dotenv_values(ENV_FILE)
        locked = self._runtime_overrides | self._persisted_overrides
        if "OPENROUTER_API_KEY" in vals and "openrouter_api_key" not in self._runtime_overrides:
            self.openrouter_api_key = self._clean_secret(vals.get("OPENROUTER_API_KEY"))
        if "OPENROUTER_BASE_URL" in vals and vals.get("OPENROUTER_BASE_URL"):
            self.openrouter_base_url = str(vals["OPENROUTER_BASE_URL"]).strip()
        if "OPENROUTER_MODEL" in vals and vals.get("OPENROUTER_MODEL") and "openrouter_model" not in locked:
            self.openrouter_model = str(vals["OPENROUTER_MODEL"]).strip()
        if "OPENROUTER_FALLBACK_MODELS" in vals and vals.get("OPENROUTER_FALLBACK_MODELS"):
            self.openrouter_fallback_models = str(vals["OPENROUTER_FALLBACK_MODELS"]).strip()
        if "OPENROUTER_RATE_LIMIT_COOLDOWN_SECONDS" in vals and vals.get("OPENROUTER_RATE_LIMIT_COOLDOWN_SECONDS"):
            try:
                self.openrouter_rate_limit_cooldown_seconds = max(
                    0, int(str(vals["OPENROUTER_RATE_LIMIT_COOLDOWN_SECONDS"]).strip())
                )
            except ValueError:
                pass
        if "EMBEDDING_PROVIDER" in vals and vals.get("EMBEDDING_PROVIDER") and "embedding_provider" not in locked:
            self.embedding_provider = str(vals["EMBEDDING_PROVIDER"]).strip()
        if "OPENROUTER_EMBEDDING_MODEL" in vals and vals.get("OPENROUTER_EMBEDDING_MODEL"):
            self.openrouter_embedding_model = str(vals["OPENROUTER_EMBEDDING_MODEL"]).strip()

        self._env_mtime = mtime
        return True

    @property
    def data_path(self) -> Path:
        p = Path(self.data_dir)
        if not p.is_absolute():
            p = ROOT_DIR / p
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def fallback_model_list(self) -> List[str]:
        return [m.strip() for m in self.openrouter_fallback_models.split(",") if m.strip()]


settings = Settings()
