"""Structural legal document chunking (ADR-0001).

Preserves the natural Vietnamese statutory hierarchy (Chương / Điều / Khoản) and attaches a
contextual header prefix `[Văn bản: <doc_id> | <title> | <section>]` to every chunk so that:
1. Hard-wrapped lines (96.79% of corpus files) are joined cleanly without destroying section boundaries.
2. Each chunk stays within the 256-token PhoBERT Bi-Encoder window (default max_words=200,
   overlap_words=25) instead of losing >50% of its tail to silent truncation.
3. Every chunk carries its canonical document number (`doc_id`) and title in its own text.

System-boundary safe: uses ONLY `lawrag.data.corpus` (never touches RES or `lawrag.data.labels`).
"""

from __future__ import annotations

import os
import re
import unicodedata
from pathlib import Path
from typing import Iterable

from lawrag.chunking.fixed_size import Chunk
from lawrag.data.corpus import VI_LOWER, VI_UPPER, YEAR_IN_ID_RE, read_corpus_doc

# v3: Unicode dash normalization, wrapped doc-type header title recovery, digit-to-lowercase wrap fix,
# issue-year tag in prefix for year-less document IDs.
LEGAL_CHUNKER_VERSION = 3

_UNICODE_DASH_RE = re.compile(r"[\u2010-\u2015\u2212]")

# Unwrap mid-sentence hard line breaks:
# 1) lowercase letter (or comma/semicolon) followed by a newline and a non-heading word (lower or ProperNoun)
# 2) digit or '%' followed by a newline and a non-heading lowercase word (e.g. "ngày 23\ntháng 10")
_STRUCTURAL_LINE_START = (
    r"(?:Phần|PHẦN|Chương|CHƯƠNG|Mục|MỤC|Điều|ĐIỀU)\s+[IVXLCDM\d]+"
    r"|(?:Căn\s+cứ|Xét\s+đề\s+nghị|Theo\s+đề\s+nghị|Nơi\s+nhận)\b"
    r"|[IVXLCDM]+\.\s"
    r"|\d+\.\s"
    r"|[a-zđ]\)\s"
)
_HARD_WRAP_RE = re.compile(
    rf"([{VI_LOWER},;])\n[ \t]*(?!(?:{_STRUCTURAL_LINE_START}))([{VI_LOWER}{VI_UPPER}])"
)
_DIGIT_WRAP_RE = re.compile(
    rf"([0-9%])\n[ \t]*(?!(?:{_STRUCTURAL_LINE_START}))([{VI_LOWER}])"
)
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")

_CHUONG_HEADING_RE = re.compile(r"^[ \t]*((?:Chương|CHƯƠNG)[ \t]+[IVXLCDM\d]+[^\n]*)", re.MULTILINE)
_DIEU_HEADING_RE = re.compile(r"^[ \t]*((?:Điều|ĐIỀU)[ \t]+\d+[a-zđ]?[ \t]*[.:][^\n]*)", re.MULTILINE)
_ROMAN_HEADING_RE = re.compile(rf"^[ \t]*([IVXLCDM]+\.[ \t]+[{VI_UPPER}][^\n]*)", re.MULTILINE)
_KHOAN_START_RE = re.compile(rf"(?:^|\n)[ \t]*(\d+\.[ \t]+[{VI_UPPER}])")

_DOC_TYPE_HEAD_RE = re.compile(
    r"^[ \t]*(LUẬT|BỘ\s+LUẬT|NGHỊ\s+ĐỊNH|THÔNG\s+TƯ(?:\s+LIÊN\s+TỊCH)?|QUYẾT\s+ĐỊNH|"
    r"NGHỊ\s+QUYẾT|THÔNG\s+BÁO|CHỈ\s+THỊ|KẾ\s+HOẠCH|HƯỚNG\s+DẪN|CÔNG\s+ĐIỆN|VĂN\s+BẢN\s+HỢP\s+NHẤT)\b",
    re.MULTILINE,
)


def clean_legal_text(raw_text: str) -> str:
    """Normalize to NFC + ASCII hyphens, unwrap mid-sentence hard line breaks, and preserve structural newlines."""
    text = _UNICODE_DASH_RE.sub("-", unicodedata.normalize("NFC", raw_text)).replace("\r\n", "\n").replace("\r", "\n")
    prev = None
    while prev != text:
        prev = text
        text = _HARD_WRAP_RE.sub(r"\1 \2", text)
        text = _DIGIT_WRAP_RE.sub(r"\1 \2", text)
    lines = [_MULTI_SPACE_RE.sub(" ", ln).strip() for ln in text.splitlines()]
    cleaned: list[str] = []
    blank_run = 0
    for ln in lines:
        if not ln:
            blank_run += 1
            if blank_run <= 1:
                cleaned.append("")
        else:
            blank_run = 0
            cleaned.append(ln)
    return "\n".join(cleaned).strip()


def extract_doc_title(cleaned_text: str, max_chars: int = 160) -> str:
    """Extract a concise document title from the first 1,500 chars of a cleaned Vietnamese legal doc."""
    head = cleaned_text[:1500]
    m = _DOC_TYPE_HEAD_RE.search(head)
    if not m:
        return ""
    doc_kind = re.sub(r"\s+", " ", m.group(1)).strip()
    tail = head[m.end() :]
    lines: list[str] = [doc_kind]
    for ln in tail.splitlines():
        s = ln.strip()
        if not s or re.match(r"^[-_*=]{3,}$", s):
            if len(lines) >= 2:
                break
            continue
        if re.match(
            r"^(?:Căn cứ|Xét đề nghị|Theo đề nghị|Điều\s+1\b|Chương\s+I\b|Phần\s+I\b|Kính gửi\b|\d+\.\s)",
            s,
            re.IGNORECASE,
        ):
            break
        lines.append(s)
        if len(" ".join(lines)) >= max_chars:
            break
    title = re.sub(r"\s+", " ", " ".join(lines)).strip()
    if len(title) > max_chars:
        title = title[:max_chars].rsplit(" ", 1)[0] + "..."
    return title


def _split_long_block_by_words(text: str, max_words: int, overlap_words: int) -> list[str]:
    words = text.split()
    if len(words) <= max_words:
        return [text.strip()] if text.strip() else []
    step = max(1, max_words - overlap_words)
    out: list[str] = []
    for start in range(0, len(words), step):
        sub = " ".join(words[start : start + max_words]).strip()
        if sub:
            out.append(sub)
        if start + max_words >= len(words):
            break
    return out


def _split_section_block(
    section_text: str,
    max_words: int,
    overlap_words: int,
    repeat_heading_lead: bool = True,
) -> list[str]:
    """Split a long section into Clause-grouped chunks, repeating `lines[0]` ONLY when `repeat_heading_lead` is True."""
    words = section_text.split()
    if len(words) <= max_words:
        return [section_text.strip()] if section_text.strip() else []

    if repeat_heading_lead:
        lines = section_text.splitlines()
        lead = lines[0].strip() if lines else ""
        body = "\n".join(lines[1:]).strip() if len(lines) > 1 else ""
        if not body:
            return _split_long_block_by_words(section_text, max_words, overlap_words)
    else:
        lead = ""
        body = section_text.strip()

    lead_words = len(lead.split()) if lead else 0
    budget = max(40, max_words - lead_words)

    starts = [m.start() for m in _KHOAN_START_RE.finditer(body)]
    if len(starts) < 2:
        pieces = _split_long_block_by_words(body, budget, overlap_words)
        return [f"{lead}\n{p}".strip() if lead else p for p in pieces]

    clauses: list[str] = []
    preamble = body[: starts[0]].strip()
    if preamble:
        clauses.append(preamble)
    for idx, s in enumerate(starts):
        e = starts[idx + 1] if idx + 1 < len(starts) else len(body)
        part = body[s:e].strip()
        if part:
            clauses.append(part)

    chunks: list[str] = []
    buf: list[str] = []
    buf_words = 0

    for cl in clauses:
        cl_w = len(cl.split())
        if cl_w > budget:
            if buf:
                chunks.append(f"{lead}\n" + "\n".join(buf) if lead else "\n".join(buf))
                buf, buf_words = [], 0
            for sub in _split_long_block_by_words(cl, budget, overlap_words):
                chunks.append(f"{lead}\n{sub}".strip() if lead else sub)
            continue
        if buf and buf_words + cl_w > budget:
            chunks.append(f"{lead}\n" + "\n".join(buf) if lead else "\n".join(buf))
            buf, buf_words = [cl], cl_w
        else:
            buf.append(cl)
            buf_words += cl_w

    if buf:
        chunks.append(f"{lead}\n" + "\n".join(buf) if lead else "\n".join(buf))
    return chunks


def _format_prefix(doc_id: str, title: str, section: str, year: int | None = None) -> str:
    id_label = f"{doc_id} (năm {year})" if (year and not YEAR_IN_ID_RE.search(doc_id)) else doc_id
    parts = [f"Văn bản: {id_label}"]
    if title:
        parts.append(title)
    if section:
        parts.append(section)
    return "[" + " | ".join(parts) + "]"


def split_legal_document(
    raw_text: str,
    doc_id: str,
    max_words: int = 200,
    overlap_words: int = 25,
    add_prefix: bool = True,
    year: int | None = None,
) -> list[tuple[str, str]]:
    """Split one legal document into `(section_label, chunk_text)` pairs."""
    cleaned = clean_legal_text(raw_text)
    if not cleaned:
        return []
    title = extract_doc_title(cleaned)

    dieu_matches = list(_DIEU_HEADING_RE.finditer(cleaned))
    markers = dieu_matches if dieu_matches else list(_ROMAN_HEADING_RE.finditer(cleaned))
    chuong_positions = [(m.start(), m.group(1).strip()) for m in _CHUONG_HEADING_RE.finditer(cleaned)]

    def _chapter_before(pos: int) -> str:
        ch = ""
        for cpos, label in chuong_positions:
            if cpos < pos:
                ch = label
            else:
                break
        return ch

    # (section_label, block_text, has_heading_lead)
    raw_sections: list[tuple[str, str, bool]] = []
    if markers:
        preamble = cleaned[: markers[0].start()].strip()
        if preamble and len(preamble.split()) >= 15:
            raw_sections.append(("Phần mở đầu", preamble, False))
        for i, m in enumerate(markers):
            start = m.start()
            end = markers[i + 1].start() if i + 1 < len(markers) else len(cleaned)
            block = cleaned[start:end].strip()
            heading = m.group(1).strip()
            short_sec = re.match(r"^(?:Điều|ĐIỀU)\s+\d+[a-zđ]?", heading)
            sec_label = short_sec.group(0) if short_sec else heading[:60]
            ch = _chapter_before(start)
            full_sec = f"{ch} - {sec_label}" if ch and len(ch) <= 50 else sec_label
            raw_sections.append((full_sec, block, True))
    else:
        raw_sections.append(("", cleaned, False))

    results: list[tuple[str, str]] = []
    for sec_label, block, has_lead in raw_sections:
        prefix = _format_prefix(doc_id, title, sec_label, year=year) if add_prefix else ""
        prefix_words = len(prefix.split()) if prefix else 0
        body_budget = max(50, max_words - prefix_words)
        pieces = _split_section_block(
            block,
            max_words=body_budget,
            overlap_words=overlap_words,
            repeat_heading_lead=has_lead,
        )
        for p in pieces:
            text = f"{prefix}\n{p}" if prefix else p
            results.append((sec_label, text.strip()))
    return results


def build_legal_chunks(
    corpus_dir: str | Path,
    max_words: int = 200,
    overlap_words: int = 25,
    add_prefix: bool = True,
    only_filenames: Iterable[str] | None = None,
) -> list[Chunk]:
    """Load `.txt` files from `corpus_dir` and split them by Vietnamese statutory structure."""
    cdir = Path(corpus_dir)
    if only_filenames is not None:
        files = sorted(only_filenames, key=lambda f: (unicodedata.normalize("NFC", f), f))
    else:
        files = sorted(
            (f for f in os.listdir(cdir) if f.endswith(".txt")),
            key=lambda f: (unicodedata.normalize("NFC", f), f),
        )

    chunks: list[Chunk] = []
    cid = 0
    for fname in files:
        fpath = cdir / fname
        meta = read_corpus_doc(fpath)
        raw = fpath.read_text(encoding="utf-8", errors="ignore")
        for section, text in split_legal_document(
            raw,
            doc_id=meta.doc_id,
            max_words=max_words,
            overlap_words=overlap_words,
            add_prefix=add_prefix,
            year=meta.year,
        ):
            chunks.append(
                Chunk(
                    chunk_id=cid,
                    doc_id=meta.doc_id,
                    filename=meta.filename,
                    text=text,
                    section=section,
                    header_id=meta.header_id,
                    year=meta.year,
                    place=meta.place,
                )
            )
            cid += 1
    return chunks
