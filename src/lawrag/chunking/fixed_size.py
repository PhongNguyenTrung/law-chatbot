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
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

from lawrag.data.corpus import filename_to_doc_id, read_corpus_doc

# Bump whenever chunk boundaries change, so `index_dir_for_config` never reuses a stale index.
# v2: exact port of LangChain keep_separator=True merging, no NFC normalisation.
CHUNKER_VERSION = 2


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
    """Same normalisation as Baseline.ipynb: `page_content.replace("\\n", " ").lower().strip()`.

    No Unicode normalisation is applied, because the baseline applies none. `\\r` never reaches
    this function: `TextLoader` and `Path.read_text` both open files in universal-newline mode.
    """
    text = raw_text
    if strip_newlines:
        text = text.replace("\n", " ")
    if lowercase:
        text = text.lower()
    return text.strip()


def _split_keep_separator_start(text: str, separator: str) -> list[str]:
    """LangChain `_split_text_with_regex(..., keep_separator=True)`: each separator starts the next piece."""
    if not separator:
        return [ch for ch in text if ch]
    parts = re.split(f"({re.escape(separator)})", text)
    splits = [parts[i] + parts[i + 1] for i in range(1, len(parts), 2)]
    if len(parts) % 2 == 0:
        splits += parts[-1:]
    splits = [parts[0], *splits]
    return [s for s in splits if s]


def _merge_splits(splits: list[str], chunk_size: int, chunk_overlap: int) -> list[str]:
    """LangChain `TextSplitter._merge_splits` with an empty join separator (keep_separator=True)."""
    docs: list[str] = []
    current: list[str] = []
    total = 0
    for d in splits:
        d_len = len(d)
        if total + d_len > chunk_size:
            if current:
                doc = "".join(current).strip()
                if doc:
                    docs.append(doc)
                while total > chunk_overlap or (total + d_len > chunk_size and total > 0):
                    total -= len(current[0])
                    current = current[1:]
        current.append(d)
        total += d_len
    doc = "".join(current).strip()
    if doc:
        docs.append(doc)
    return docs


def split_text_recursive_char(
    text: str,
    chunk_size: int = 2000,
    chunk_overlap: int = 50,
    separators: tuple[str, ...] = ("\n\n", "\n", " ", ""),
) -> list[str]:
    """Port of LangChain `RecursiveCharacterTextSplitter.split_text` with its defaults.

    Defaults matched: `keep_separator=True` (separator kept at the start of the next piece and
    counted in its length), `strip_whitespace=True`, `is_separator_regex=False`, `length_function=len`.
    `tests/test_phase2_pipeline.py` checks this port against reference outputs.
    """
    separator = separators[-1]
    new_separators: tuple[str, ...] = ()
    for i, s in enumerate(separators):
        if not s:
            separator = s
            break
        if s in text:
            separator = s
            new_separators = separators[i + 1 :]
            break

    splits = _split_keep_separator_start(text, separator)
    final_chunks: list[str] = []
    good_splits: list[str] = []
    for s in splits:
        if len(s) < chunk_size:
            good_splits.append(s)
        else:
            if good_splits:
                final_chunks.extend(_merge_splits(good_splits, chunk_size, chunk_overlap))
                good_splits = []
            if not new_separators:
                final_chunks.append(s)
            else:
                final_chunks.extend(split_text_recursive_char(s, chunk_size, chunk_overlap, new_separators))
    if good_splits:
        final_chunks.extend(_merge_splits(good_splits, chunk_size, chunk_overlap))
    return final_chunks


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
        raw = fpath.read_text(encoding="utf-8")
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
