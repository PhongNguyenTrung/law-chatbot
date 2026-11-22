"""Fixed-size character chunking that reproduces RAG-assignment/Baseline.ipynb.

In the baseline:
- Each `.txt` file is read as UTF-8, newlines replaced by space, lowercased, stripped.
- `RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=50)` splits the text.
- The baseline dropped all metadata (`Metadata: {}`). Here we attach `doc_id` and
  `filename` in metadata so we can measure retrieval Hit@k/MRR@k without altering
  the chunk `text` itself.
"""

from __future__ import annotations

import os
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

from lawrag.data.corpus import filename_to_doc_id, read_corpus_doc


@dataclass
class Chunk:
    chunk_id: int
    doc_id: str
    filename: str
    text: str
    section: str = ""
    header_id: str | None = None
    year: int | None = None
    place: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def normalize_baseline_doc(raw_text: str, lowercase: bool = True, strip_newlines: bool = True) -> str:
    text = unicodedata.normalize("NFC", raw_text)
    if strip_newlines:
        text = text.replace("\n", " ").replace("\r", " ")
    if lowercase:
        text = text.lower()
    return text.strip()


def split_text_recursive_char(
    text: str,
    chunk_size: int = 2000,
    chunk_overlap: int = 50,
    separators: tuple[str, ...] = ("\n\n", "\n", " ", ""),
) -> list[str]:
    """Pure-Python equivalent of LangChain's RecursiveCharacterTextSplitter."""
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    # Pick the first separator that appears in text
    sep = ""
    next_seps: tuple[str, ...] = ()
    for i, s in enumerate(separators):
        if s == "" or s in text:
            sep = s
            next_seps = separators[i + 1 :]
            break

    splits = text.split(sep) if sep else list(text)
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0
    sep_len = len(sep)

    for part in splits:
        if part == "" and not sep:
            continue
        part_len = len(part)
        added_len = part_len + (sep_len if current else 0)

        if current_len + added_len > chunk_size and current:
            merged = sep.join(current).strip()
            if merged:
                chunks.append(merged)
            # Keep overlap from the tail of `current`
            while current and (
                current_len > chunk_overlap
                or (current_len + part_len + (sep_len if current else 0) > chunk_size and len(current) > 1)
            ):
                removed = current.pop(0)
                current_len -= len(removed) + (sep_len if current else 0)
            if current and current_len + part_len + sep_len > chunk_size:
                current.clear()
                current_len = 0

        if part_len > chunk_size:
            if current:
                merged = sep.join(current).strip()
                if merged:
                    chunks.append(merged)
                current.clear()
                current_len = 0
            if next_seps:
                chunks.extend(split_text_recursive_char(part, chunk_size, chunk_overlap, next_seps))
            else:
                step = max(1, chunk_size - chunk_overlap)
                for start in range(0, part_len, step):
                    sub = part[start : start + chunk_size].strip()
                    if sub:
                        chunks.append(sub)
        else:
            current.append(part)
            current_len += part_len + (sep_len if len(current) > 1 else 0)

    if current:
        merged = sep.join(current).strip()
        if merged:
            chunks.append(merged)
    return chunks


def build_baseline_chunks(
    corpus_dir: str | Path,
    chunk_size: int = 2000,
    chunk_overlap: int = 50,
    lowercase: bool = True,
    strip_newlines: bool = True,
    only_filenames: Iterable[str] | None = None,
) -> list[Chunk]:
    """Load `.txt` files from `corpus_dir` and split them exactly like Baseline.ipynb."""
    cdir = Path(corpus_dir)
    if only_filenames is not None:
        files = sorted(only_filenames)
    else:
        files = sorted(f for f in os.listdir(cdir) if f.endswith(".txt"))

    chunks: list[Chunk] = []
    cid = 0
    for fname in files:
        fpath = cdir / fname
        meta = read_corpus_doc(fpath)
        raw = fpath.read_text(encoding="utf-8", errors="ignore")
        norm = normalize_baseline_doc(raw, lowercase=lowercase, strip_newlines=strip_newlines)
        for piece in split_text_recursive_char(norm, chunk_size=chunk_size, chunk_overlap=chunk_overlap):
            chunks.append(
                Chunk(
                    chunk_id=cid,
                    doc_id=meta.doc_id,
                    filename=meta.filename,
                    text=piece,
                    header_id=meta.header_id,
                    year=meta.year,
                    place=meta.place,
                )
            )
            cid += 1
    return chunks
