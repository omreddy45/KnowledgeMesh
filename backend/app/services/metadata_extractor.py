from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from app.services.query_router import normalize_text

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_AFFILIATION_HINTS = (
    "department",
    "university",
    "institute",
    "college",
    "school",
    "faculty",
    "laboratory",
    "centre",
    "center",
    "academy",
    "polytechnic",
)
_AUTHOR_STOP_WORDS = {
    "abstract",
    "introduction",
    "keywords",
    "index",
    "terms",
    "department",
    "university",
    "institute",
    "college",
    "school",
    "india",
    "usa",
    "ieee",
    "paper",
    "system",
    "systems",
    "the",
    "and",
    "for",
    "with",
}


def _looks_like_affiliation(line: str) -> bool:
    low = normalize_text(line).lower()
    if _EMAIL_RE.search(line):
        return True
    return any(hint in low for hint in _AFFILIATION_HINTS)


def _clean_person_candidate(raw: str) -> Optional[str]:
    cleaned = _EMAIL_RE.sub(" ", raw)
    cleaned = normalize_text(cleaned)
    cleaned = re.sub(r"[^A-Za-z\s.'\-]+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ,.;:-–—·")
    if not cleaned:
        return None
    words = cleaned.split()
    if not (2 <= len(words) <= 4):
        return None
    lower_words = [w.lower() for w in words]
    if any(w in _AUTHOR_STOP_WORDS for w in lower_words):
        return None
    # Every word should be mostly alphabetic and start uppercase (author name heuristic)
    for w in words:
        alpha = re.sub(r"[^A-Za-z.\-']", "", w)
        if len(alpha) < 2 or not alpha[0].isupper():
            return None
    return cleaned


def _extract_institution_name(line: str) -> Optional[str]:
    cleaned = _EMAIL_RE.sub(" ", line)
    cleaned = normalize_text(cleaned)
    cleaned = re.sub(r"\b\d+\b", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ,.;:-")
    if not cleaned or len(cleaned) < 5:
        return None
    parts = [p.strip() for p in cleaned.split(",") if p.strip()]
    # Prefer the specific institution segment (e.g. "Vishwakarma Institute of Technology, Pune, India")
    for idx, part in enumerate(parts):
        low = part.lower()
        if any(h in low for h in ("university", "institute", "college", "school", "academy", "laboratory")):
            # Include trailing city/country parts if concise
            tail = ", ".join(parts[idx : idx + 3])
            return tail
    return cleaned if any(h in cleaned.lower() for h in _AFFILIATION_HINTS) else None


def parse_header_metadata(
    lines: List[str],
    filename: str = "",
    core_title: Optional[str] = None,
) -> Dict[str, Any]:
    """Extract paper/document title, authors, affiliations, and abstract from header lines."""
    expanded_lines: List[str] = []
    for ln in lines[:40]:
        s = ln.strip()
        if not s:
            continue
        m_abs = re.search(r"\b(Abstract\b[.:]?)", s)
        if m_abs and m_abs.start() > 0:
            before = s[: m_abs.start()].strip()
            after = s[m_abs.start() :].strip()
            if before:
                expanded_lines.append(before)
            if after:
                expanded_lines.append(after)
        else:
            expanded_lines.append(s)

    extracted_title = (core_title or "").strip()
    if extracted_title.lower() in {"", "word document", "document", "title", filename.strip().lower()}:
        extracted_title = ""

    body_start_idx = 0
    if not extracted_title and expanded_lines:
        first = expanded_lines[0]
        if not re.match(r"^(?:abstract|keywords?|1\.?\s+introduction)\b", first, re.IGNORECASE):
            if 8 <= len(first) <= 220 and not _EMAIL_RE.search(first):
                extracted_title = normalize_text(first).strip()
                body_start_idx = 1
    elif extracted_title and expanded_lines:
        first_norm = normalize_text(expanded_lines[0]).strip().lower()
        if first_norm == normalize_text(extracted_title).strip().lower():
            body_start_idx = 1

    header_block: List[str] = []
    abstract_text = ""
    for idx, ln in enumerate(expanded_lines[body_start_idx:], start=body_start_idx):
        if re.match(r"^(?:keywords?|1\.?\s+introduction|introduction)\b", ln, re.IGNORECASE):
            break
        if re.match(r"^abstract\b[.:]?", ln, re.IGNORECASE):
            abstract_text = re.sub(r"^abstract\b[.:]?\s*", "", ln, flags=re.IGNORECASE).strip()
            # Grab up to 3 lines of abstract
            for extra in expanded_lines[idx + 1 : idx + 4]:
                if re.match(r"^(?:keywords?|1\.?\s+introduction)\b", extra, re.IGNORECASE):
                    break
                abstract_text = f"{abstract_text} {extra}".strip()
            break
        header_block.append(ln)
        if len(header_block) >= 10:
            break

    author_lines: List[str] = []
    affiliation_lines: List[str] = []
    for ln in header_block:
        if _looks_like_affiliation(ln):
            affiliation_lines.append(ln)
        elif not affiliation_lines:
            author_lines.append(ln)

    authors: List[str] = []
    if author_lines:
        joined_authors = " ".join(author_lines)
        # Only parse as author list if comma/semicolon-separated or concise name list without verb sentences
        raw_parts = re.split(r"\s*[,;]\s*|\s+\band\b\s+", joined_authors)
        if len(raw_parts) >= 2 or len(joined_authors.split()) <= 5:
            for part in raw_parts:
                cand = _clean_person_candidate(part)
                if cand and cand not in authors:
                    authors.append(cand)

    affiliations: List[str] = []
    if authors:
        for ln in affiliation_lines:
            inst = _extract_institution_name(ln)
            if inst and inst not in affiliations:
                affiliations.append(inst)

    return {
        "extracted_title": extracted_title,
        "authors": authors,
        "affiliations": affiliations,
        "abstract": abstract_text,
    }


def extract_pdf_metadata(doc: Any, filename: str) -> Dict[str, Any]:
    """Extract PDF title via largest-font page-1 spans plus author/affiliation lines below it."""
    core_title = str((doc.metadata or {}).get("title") or "").strip()
    if len(doc) == 0:
        return {"extracted_title": core_title, "authors": [], "affiliations": [], "abstract": ""}

    page0 = doc[0]
    raw_dict = page0.get_text("dict")
    spans: List[Tuple[float, float, float, str]] = []
    for block in raw_dict.get("blocks", []):
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                txt = str(span.get("text") or "").strip()
                if not txt:
                    continue
                bbox = span.get("bbox") or (0.0, 0.0, 0.0, 0.0)
                spans.append((float(span.get("size", 0.0)), float(bbox[1]), float(bbox[0]), txt))

    if not spans:
        return {"extracted_title": core_title, "authors": [], "affiliations": [], "abstract": ""}

    # Largest font size on page 1 among non-trivial spans
    candidate_sizes = [sz for sz, _, _, txt in spans if len(txt) >= 4]
    max_size = max(candidate_sizes) if candidate_sizes else max(sz for sz, _, _, _ in spans)
    title_spans = sorted(
        [(y, x, txt) for sz, y, x, txt in spans if sz >= max_size - 0.5 and len(txt) >= 2],
        key=lambda item: (round(item[0], 1), item[1]),
    )

    largest_title = ""
    title_max_y = 0.0
    if title_spans:
        # Stop if a lower heading has the same font size further down the page
        first_y = title_spans[0][0]
        top_title_spans = [item for item in title_spans if (item[0] - first_y) <= 80.0]
        largest_title = normalize_text(" ".join(txt for _, _, txt in top_title_spans)).strip()
        title_max_y = max(y for y, _, _ in top_title_spans)

    chosen_title = core_title or largest_title
    # Group remaining lines below title by vertical coordinate
    below_spans = sorted(
        [(y, x, txt) for _, y, x, txt in spans if y > title_max_y + 2.0],
        key=lambda item: (round(item[0] / 4.0) * 4.0, item[1]),
    )
    grouped_lines: List[str] = []
    cur_y: Optional[float] = None
    cur_buf: List[str] = []
    for y, _, txt in below_spans:
        if cur_y is None or abs(y - cur_y) <= 4.0:
            cur_buf.append(txt)
            if cur_y is None:
                cur_y = y
        else:
            grouped_lines.append(" ".join(cur_buf))
            cur_y = y
            cur_buf = [txt]
        if len(grouped_lines) >= 25:
            break
    if cur_buf and len(grouped_lines) < 25:
        grouped_lines.append(" ".join(cur_buf))

    meta = parse_header_metadata(grouped_lines, filename=filename, core_title=chosen_title)
    if chosen_title and not meta["extracted_title"]:
        meta["extracted_title"] = chosen_title
    return meta
