"""Chunk statistics of the Baseline splitter, used in report Section 3.

Reads every `.txt` entry of `Dataset.zip` directly instead of `export_1/`: on a case-insensitive
file system (macOS) `khôngsố.txt` and `Khôngsố.txt` collide when unzipped, so the local folder
holds 16.439 files while Colab (and Baseline.ipynb) see 16.440.

Usage:
    python scripts/baseline_stats.py [--zip data/raw/Dataset.zip] [--out results/baseline_stats.json]
"""

from __future__ import annotations

import argparse
import io
import json
import statistics
import zipfile
from pathlib import Path

from lawrag.chunking.fixed_size import normalize_baseline_doc, split_text_recursive_char
from lawrag.config import get_paths

EMBEDDING_MAX_TOKENS = 256  # max_seq_length of keepitreal/vietnamese-sbert


def main() -> None:
    paths = get_paths().ensure()
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", type=Path, default=paths.raw / "Dataset.zip")
    ap.add_argument("--out", type=Path, default=paths.results / "baseline_stats.json")
    args = ap.parse_args()

    n_files = 0
    words_per_chunk: list[int] = []
    with zipfile.ZipFile(args.zip) as z:
        for name in z.namelist():
            if not name.endswith(".txt"):
                continue
            n_files += 1
            # TextIOWrapper with newline=None = universal newlines, like TextLoader's open()
            with io.TextIOWrapper(z.open(name), encoding="utf-8", newline=None) as fh:
                text = normalize_baseline_doc(fh.read())
            for piece in split_text_recursive_char(text, chunk_size=2000, chunk_overlap=50):
                words_per_chunk.append(len(piece.split()))

    n = len(words_per_chunk)
    # Every whitespace-separated word yields at least one subword token, so a chunk with more
    # than 256 words is certainly truncated by the 256-token embedding model.
    over = sum(w > EMBEDDING_MAX_TOKENS for w in words_per_chunk)
    stats = {
        "n_files": n_files,
        "n_chunks": n,
        "chunk_size": 2000,
        "chunk_overlap": 50,
        "words_per_chunk_mean": round(statistics.fmean(words_per_chunk), 1),
        "words_per_chunk_median": statistics.median(words_per_chunk),
        "embedding_max_tokens": EMBEDDING_MAX_TOKENS,
        "share_chunks_over_max_tokens_words": round(over / n, 4),
        "min_tokens_dropped_share_mean": round(
            statistics.fmean(max(0, w - EMBEDDING_MAX_TOKENS) / w for w in words_per_chunk if w), 4
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
