"""Corpus-derived law title -> document number lookup for E5 metadata boosting.

System-boundary safe (AGENTS.md Rule 2): builds the lookup table AUTOMATICALLY from the
legal corpus `export_1/` headers only (never imports `lawrag.data.res` or `lawrag.data.labels`).
"""

from __future__ import annotations

import os
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

from lawrag.data.corpus import extract_doc_numbers, read_corpus_doc

_LAW_HEAD_RE = re.compile(r"^[ \t]*(BỘ\s+LUẬT|LUẬT)(?:[ \t]+([^\n]+))?[ \t]*$", re.MULTILINE)


def _norm_title(s: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", s)).strip().lower()


@lru_cache(maxsize=4)
def build_corpus_law_title_map(corpus_dir: str) -> dict[str, str]:
    """Scan `export_1/` headers to map `'bộ luật lao động 2019'` -> `'45/2019/QH14'` automatically."""
    cdir = Path(corpus_dir)
    if not cdir.exists():
        return {}
    mapping: dict[str, str] = {}
    for fname in sorted(os.listdir(cdir)):
        if not fname.endswith(".txt"):
            continue
        # Only National Assembly laws ("QH") or consolidations ("VBHN-VPQH") carry law titles.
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
            if re.match(r"^(?:Căn cứ|Chương\s+I|Điều\s+1|Luật\s+số|Quốc\s+hội)", s, re.IGNORECASE):
                break
            if any(ch.islower() for ch in s):
                break
            name_lines.append(s)
            if len(name_lines) >= 2:
                break
        if not name_lines:
            continue
        title = _norm_title(f"{kind} {' '.join(name_lines)}")
        # Prefer direct QH law numbers over VBHN consolidations when both share a title+year.
        key = f"{title} {meta.year}"
        if key not in mapping or ("VBHN" in mapping[key] and "QH" in meta.doc_id and "VBHN" not in meta.doc_id):
            mapping[key] = meta.doc_id
        key_nam = f"{title} năm {meta.year}"
        if key_nam not in mapping or ("VBHN" in mapping[key_nam] and "QH" in meta.doc_id and "VBHN" not in meta.doc_id):
            mapping[key_nam] = meta.doc_id
    return mapping


def extract_query_doc_ids(query: str, corpus_dir: str | Path | None = None) -> set[str]:
    """Extract canonical document numbers mentioned in a user query (numbers + corpus-derived law titles)."""
    found = set(extract_doc_numbers(query))
    if corpus_dir is not None:
        title_map = build_corpus_law_title_map(str(Path(corpus_dir).resolve()))
        q_low = _norm_title(query)
        for title_key, doc_id in title_map.items():
            if title_key in q_low:
                found.add(doc_id)
    return found
