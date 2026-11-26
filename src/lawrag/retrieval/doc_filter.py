"""Corpus-derived law title -> document number lookup & query citation hints for E5 metadata boosting.

System-boundary safe (AGENTS.md Rule 2): builds the lookup table AUTOMATICALLY from the
legal corpus `export_1/` headers only (never imports `lawrag.data.res` or `lawrag.data.labels`).
"""

from __future__ import annotations

import os
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

from lawrag.data.corpus import YEAR_IN_ID_RE, extract_doc_numbers, read_corpus_doc

_LAW_HEAD_RE = re.compile(r"^[ \t]*(BỘ\s+LUẬT|LUẬT)(?:[ \t]+([^\n]+))?[ \t]*$", re.MULTILINE)
_UNICODE_DASH_RE = re.compile(r"[\u2010-\u2015\u2212]")


def _norm_hyphens(s: str) -> str:
    return _UNICODE_DASH_RE.sub("-", unicodedata.normalize("NFC", str(s)))


def _norm_title(s: str) -> str:
    return re.sub(r"\s+", " ", _norm_hyphens(s)).strip().lower()


@lru_cache(maxsize=4)
def build_corpus_law_title_entries(corpus_dir: str) -> tuple[tuple[str, str, int], ...]:
    """Scan `export_1/` headers to extract `(title_with_year, doc_id, issue_year)` tuples automatically."""
    cdir = Path(corpus_dir)
    if not cdir.exists():
        return ()
    mapping: dict[str, tuple[str, int]] = {}
    for fname in sorted(os.listdir(cdir)):
        if not fname.endswith(".txt"):
            continue
        if "QH" not in fname.upper():
            continue
        fpath = cdir / fname
        meta = read_corpus_doc(fpath)
        if not meta.year:
            continue
        with open(fpath, encoding="utf-8", errors="ignore") as fh:
            head = unicodedata.normalize("NFC", fh.read(1500))
        m = _LAW_HEAD_RE.search(head)
        if not m:
            continue
        kind = re.sub(r"\s+", " ", m.group(1)).strip().lower()
        inline = (m.group(2) or "").strip()
        if inline and (re.match(r"^(?:số|của|nước)\b", inline, re.IGNORECASE) or any(ch.islower() for ch in inline)):
            inline = ""
        name_lines = [inline] if inline else []
        after = head[m.end() :]
        for ln in after.splitlines():
            s = ln.strip()
            if not s:
                if name_lines:
                    break
                continue
            if re.match(r"^(?:Của\s+Quốc\s+hội|Luật\s+số|Số\s*:)", s, re.IGNORECASE):
                if name_lines:
                    break
                continue
            if re.match(r"^(?:Căn cứ|Chương\s+I|Điều\s+1|Quốc\s+hội)", s, re.IGNORECASE):
                break
            if any(ch.islower() for ch in s):
                break
            name_lines.append(s)
            if len(name_lines) >= 2:
                break
        if not name_lines:
            continue
        title = _norm_title(f"{kind} {' '.join(name_lines)}")
        for key in (f"{title} {meta.year}", f"{title} năm {meta.year}"):
            # Prefer direct QH law numbers over VBHN consolidations when both share a title+year.
            if key not in mapping or ("VBHN" in mapping[key][0] and "QH" in meta.doc_id and "VBHN" not in meta.doc_id):
                mapping[key] = (meta.doc_id, int(meta.year))
    # Sort longest title first so longer specific titles match before shorter substrings.
    return tuple((k, v[0], v[1]) for k, v in sorted(mapping.items(), key=lambda kv: (-len(kv[0]), kv[0])))


def build_corpus_law_title_map(corpus_dir: str) -> dict[str, str]:
    """Map `'bộ luật lao động 2019'` -> `'45/2019/QH14'` (backwards-compatible dict view)."""
    return {k: doc_id for k, doc_id, _yr in build_corpus_law_title_entries(corpus_dir)}


def _explicit_year_for_id(doc_id: str, query: str) -> int | None:
    """Return the explicit year attached to `doc_id` in `query`, if any."""
    m_in = YEAR_IN_ID_RE.search(doc_id)
    if m_in:
        return int(m_in.group(1))
    s = _norm_hyphens(query)
    pat = re.compile(rf"(?<![\w/]){re.escape(doc_id)}(?!\w|-\w)", re.IGNORECASE)
    for m in pat.finditer(s):
        tail = s[m.end() : m.end() + 40]
        y = re.match(
            r"\s*(?:/|năm\s+|ngày\s+\d{1,2}(?:\s+tháng\s+|/)\d{1,2}(?:\s+năm\s+|/))((?:19|20)\d\d)\b",
            tail,
            flags=re.IGNORECASE,
        )
        if y:
            return int(y.group(1))
    return None


def build_law_title_entries_from_chunks(chunks_by_doc: dict[str, list]) -> tuple[tuple[str, str, int], ...]:
    """Fallback builder extracting `(title_with_year, doc_id, year)` directly from loaded chunks when `corpus_dir` is absent."""
    mapping: dict[str, tuple[str, int]] = {}
    for doc_id, clist in sorted(chunks_by_doc.items()):
        if "QH" not in doc_id.upper() or not clist:
            continue
        first = clist[0]
        yr = getattr(first, "year", None)
        if not yr:
            m_yr = YEAR_IN_ID_RE.search(doc_id)
            yr = int(m_yr.group(1)) if m_yr else None
        if not yr:
            continue
        txt = _norm_hyphens(getattr(first, "text", ""))
        if not txt.startswith("[Văn bản:"):
            continue
        end_bracket = txt.find("]")
        if end_bracket <= 0:
            continue
        parts = [p.strip() for p in txt[1:end_bracket].split("|")]
        if len(parts) < 2:
            continue
        raw_title = parts[1]
        if not re.match(r"^(?:BỘ\s+LUẬT|LUẬT)\b", raw_title, re.IGNORECASE):
            continue
        title = _norm_title(re.sub(r"\.{3}$", "", raw_title))
        for key in (f"{title} {yr}", f"{title} năm {yr}"):
            if key not in mapping or ("VBHN" in mapping[key][0] and "QH" in doc_id and "VBHN" not in doc_id):
                mapping[key] = (doc_id, int(yr))
    return tuple((k, v[0], v[1]) for k, v in sorted(mapping.items(), key=lambda kv: (-len(kv[0]), kv[0])))


def extract_query_doc_hints(
    query: str,
    corpus_dir: str | Path | None = None,
    fallback_entries: tuple[tuple[str, str, int], ...] = (),
) -> dict[str, int | None]:
    """Extract `{doc_id: required_year_or_None}` mentioned in a user query.

    Normalizes Unicode hyphens (`U+2011` etc.) first so citations like `15/2024/TT‑NHNN`
    are parsed intact, and preserves explicit issue years so year-less IDs like
    `145/QĐ-TTG` or `14/VBHN-VPQH` never boost a different year's file.
    """
    q_clean = _norm_hyphens(query)
    hints: dict[str, int | None] = {}
    for did in extract_doc_numbers(q_clean):
        hints[did] = _explicit_year_for_id(did, q_clean)

    entries: tuple[tuple[str, str, int], ...] = ()
    if corpus_dir is not None and Path(corpus_dir).exists():
        entries = build_corpus_law_title_entries(str(Path(corpus_dir).resolve()))
    elif fallback_entries:
        entries = fallback_entries

    if entries:
        q_low = _norm_title(q_clean)
        for title_key, doc_id, yr in entries:
            if re.search(rf"(?<!\w){re.escape(title_key)}(?!\w)", q_low):
                hints.setdefault(doc_id, yr)
    return hints


def extract_query_doc_ids(query: str, corpus_dir: str | Path | None = None) -> set[str]:
    """Convenience wrapper returning the set of canonical `doc_id`s mentioned in `query`."""
    return set(extract_query_doc_hints(query, corpus_dir=corpus_dir).keys())
