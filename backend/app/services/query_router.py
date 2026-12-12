from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Set

_SUPERSCRIPT_AND_MARKER_RE = re.compile(r"[\u2070\u00b9\u00b2\u00b3\u2074-\u2079\u207a\u207b*†‡]+")


def normalize_text(text: str) -> str:
    """Normalize superscripts/footnote markers to spaces before NFKC so 'Parab⁴' -> 'Parab'."""
    if not text:
        return ""
    cleaned = _SUPERSCRIPT_AND_MARKER_RE.sub(" ", text)
    cleaned = unicodedata.normalize("NFKC", cleaned)
    return re.sub(r"[ \t]+", " ", cleaned)

QUERY_STOPWORDS: Set[str] = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "between", "by",
    "can", "could", "describe", "did", "difference", "differences", "do", "does",
    "document", "documents", "explain", "file", "files", "for", "from", "give",
    "have", "how", "in", "into", "is", "it", "its", "me", "of", "on", "or",
    "paper", "papers", "summarize", "summary", "tell", "that", "the", "their",
    "them", "there", "these", "this", "those", "to", "used", "using", "was",
    "were", "what", "when", "where", "which", "who", "why", "will", "with", "would",
}

_GREETING_EXACT = {
    "hi", "hii", "hiii", "hello", "hey", "heyy", "hiya", "yo", "sup",
    "good morning", "good afternoon", "good evening", "how are you",
    "hi how are you", "hii how are you", "hello how are you", "hey how are you",
    "howdy", "greetings", "thanks", "thank you", "ok", "okay",
}

_GREETING_PREFIX_RE = re.compile(
    r"^(?:hi+|hello|hey+|howdy|good\s+(?:morning|afternoon|evening)|greetings)\b[\s,!?.]*(?:how\s+are\s+you(?:\s+doing)?|there)?[\s!?.]*$",
    re.IGNORECASE,
)

_RELATIONSHIP_KEYWORDS = (
    "connect", "connected", "connection", "relationship", "relationships",
    "depend", "depends", "dependency", "dependencies", "link", "linked",
    "path", "trace", "impact", "affect", "affected", "interact", "interacts",
    "flow", "between", "difference", "compare", "vs",
)

_DOCUMENT_KEYWORDS = (
    "document", "documents", "paper", "pdf", "docx", "file", "files",
    "report", "spec", "specification", "prompt", "summarize", "summary",
    "according to", "mentioned", "cite", "citation",
)

_TECH_STACK_KEYWORDS = (
    "technology", "technologies", "tech stack", "stack", "framework", "frameworks",
    "library", "libraries", "language", "languages", "frontend", "backend",
    "tool", "tools", "styling", "design system", "architecture", "system",
)

_METADATA_PATTERNS = (
    re.compile(r"\b(?:title|abstract|keywords?|affiliations?|published|written\s+by|who\s+wrote)\b", re.IGNORECASE),
    re.compile(r"\bauthors?\b", re.IGNORECASE),
)

_OFF_TOPIC_HINTS = (
    "recipe", "cook", "cooking", "bake", "baking", "banana", "pizza", "pasta",
    "weather", "forecast", "cricket", "football", "soccer", "fifa", "world cup",
    "olympics", "tournament", "movie", "song", "lyrics", "horoscope", "zodiac",
    "joke", "poem",
)


@dataclass(frozen=True)
class QueryRoute:
    intent: str  # greeting | metadata_question | document_question | entity_question | relationship_question | technical_question | out_of_context
    skip_retrieval: bool
    is_tech_stack_query: bool
    content_tokens: Set[str]
    direct_reply: str | None = None


def stem_token(tok: str) -> str:
    """Conservative English inflection stemmer for corpus vocabulary matching."""
    t = tok.lower().strip()
    if len(t) <= 3:
        return t
    if t.endswith("ies") and len(t) >= 5:
        return t[:-3] + "y"
    if t.endswith(("shes", "ches", "xes", "zes", "sses")) and len(t) >= 5:
        return t[:-2]
    if t.endswith("ing") and len(t) >= 6:
        return t[:-3]
    if t.endswith("ed") and len(t) >= 5:
        return t[:-2]
    if t.endswith("s") and not t.endswith("ss") and len(t) >= 4:
        return t[:-1]
    return t


GENERIC_QUERY_FRAMING_TOKENS: Set[str] = {
    "about", "abstract", "advantage", "advantages", "affiliation", "affiliations",
    "architecture", "author", "authors", "benefit", "benefits", "built",
    "component", "components", "connect", "connected", "connection", "context",
    "create", "created", "creator", "creators", "define", "dependency",
    "dependencies", "describe", "design", "detail", "details", "develop",
    "developed", "developer", "developers", "entity", "entities", "example",
    "examples", "explain", "feature", "features", "flow", "goal", "goals",
    "help", "implement", "implementation", "information", "interact",
    "interacts", "interaction", "issue", "issues", "keyword", "keywords",
    "layer", "layers", "limitation", "limitations", "main", "mention",
    "mentioned", "method", "methods", "metric", "metrics", "overview", "part",
    "parts", "perform", "performs", "problem", "process", "published",
    "purpose", "relate", "related", "relation", "relationship", "relationships",
    "research", "role", "roles", "stack", "step", "steps", "structure",
    "support", "supported", "system", "systems", "tech", "technologies",
    "technology", "title", "tool", "tools", "work", "working", "workflow",
    "works", "written", "wrote",
}


def extract_content_tokens(text: str) -> Set[str]:
    norm = normalize_text(text)
    tokens = re.findall(r"[a-z0-9_]+", norm.lower())
    return {t for t in tokens if len(t) >= 2 and t not in QUERY_STOPWORDS}


def extract_focus_tokens(text: str) -> Set[str]:
    """Return substantive subject tokens, omitting generic framing words when possible."""
    tokens = extract_content_tokens(text)
    focused = {t for t in tokens if t not in GENERIC_QUERY_FRAMING_TOKENS}
    return focused or tokens


def is_simple_factual_query(question: str, route: "QueryRoute") -> bool:
    if route.intent == "metadata_question":
        return True
    lower = normalize_text(question).lower().strip()
    if any(w in lower for w in ("explain", "summarize", "compare", "difference", "architecture", "how does", "why does")):
        return False
    if route.intent == "entity_question":
        return True
    if re.search(r"\b(?:is|are|was|were)\b.+\b(?:mentioned|included|cited|listed)\b", lower):
        return True
    if re.match(r"^(?:who\s+is|who\s+are)\b", lower):
        return True
    return False


def classify_query(question: str) -> QueryRoute:
    cleaned = normalize_text(question).strip()
    normalized = re.sub(r"[^\w\s]", " ", cleaned.lower())
    normalized = re.sub(r"\s+", " ", normalized).strip()
    content_tokens = extract_content_tokens(cleaned)

    # 1. Greeting detection
    if normalized in _GREETING_EXACT or _GREETING_PREFIX_RE.match(cleaned):
        if "thank" in normalized:
            reply = "You're welcome! Let me know if you'd like to query your documents or explore the knowledge graph."
        else:
            reply = "Hello! I'm doing well. Ask a question about your indexed documents or knowledge graph whenever you're ready."
        return QueryRoute(
            intent="greeting",
            skip_retrieval=True,
            is_tech_stack_query=False,
            content_tokens=content_tokens,
            direct_reply=reply,
        )

    lower = cleaned.lower()
    is_tech_stack = any(
        kw in lower
        for kw in ("technologies", "tech stack", "frameworks", "libraries", "programming language", "used in the frontend", "used in the backend")
    )

    # 2. Explicit out-of-context check (non-technical everyday topics)
    if any(re.search(rf"\b{re.escape(w)}\b", lower) for w in _OFF_TOPIC_HINTS):
        return QueryRoute(
            intent="out_of_context",
            skip_retrieval=False,  # Let retrieval check corpus with strict thresholds just in case a doc actually mentions it
            is_tech_stack_query=False,
            content_tokens=content_tokens,
        )

    # 3. Document metadata question (title, authors, abstract, keywords, affiliation, published)
    if not is_tech_stack and any(pat.search(lower) for pat in _METADATA_PATTERNS):
        return QueryRoute(
            intent="metadata_question",
            skip_retrieval=False,
            is_tech_stack_query=False,
            content_tokens=content_tokens,
        )

    # 3. Relationship question
    if any(kw in lower for kw in _RELATIONSHIP_KEYWORDS):
        return QueryRoute(
            intent="relationship_question",
            skip_retrieval=False,
            is_tech_stack_query=is_tech_stack,
            content_tokens=content_tokens,
        )

    # 4. Document question
    if any(kw in lower for kw in _DOCUMENT_KEYWORDS):
        return QueryRoute(
            intent="document_question",
            skip_retrieval=False,
            is_tech_stack_query=is_tech_stack,
            content_tokens=content_tokens,
        )

    # 5. Entity question ("what is X", "who is X", "define X")
    if re.match(r"^(?:what\s+is|who\s+is|define|describe)\b", lower) and not is_tech_stack:
        return QueryRoute(
            intent="entity_question",
            skip_retrieval=False,
            is_tech_stack_query=False,
            content_tokens=content_tokens,
        )

    # 6. Technical / general architecture question
    if any(kw in lower for kw in _TECH_STACK_KEYWORDS) or len(content_tokens) >= 1:
        return QueryRoute(
            intent="technical_question",
            skip_retrieval=False,
            is_tech_stack_query=is_tech_stack,
            content_tokens=content_tokens,
        )

    return QueryRoute(
        intent="out_of_context",
        skip_retrieval=False,
        is_tech_stack_query=False,
        content_tokens=content_tokens,
    )
