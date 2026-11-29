"""Build a FAISS dense index for a given experiment config YAML.

Usage:
    python scripts/build_index.py --config configs/e0_baseline.yaml [--batch-size 256]
"""

from __future__ import annotations

import argparse
from pathlib import Path

from lawrag.chunking.fixed_size import build_baseline_chunks
from lawrag.config import get_paths
from lawrag.eval.runner import load_experiment_config
from lawrag.index.dense_faiss import DenseFaissIndex, chunks_fingerprint, index_dir_for_config
from lawrag.seed import seed_everything


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default="configs/e0_baseline.yaml")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--shard-size", type=int, default=25000)
    args = ap.parse_args()

    cfg = load_experiment_config(args.config)
    seed_everything(cfg.get("seed", 42))
    paths = get_paths().ensure()
    out_dir = index_dir_for_config(cfg, paths.artifacts)

    chk = cfg["chunking"]
    print(f"Chunking corpus at {paths.corpus_dir} with {chk}...")
    chunks = build_baseline_chunks(
        paths.corpus_dir,
        chunk_size=chk.get("chunk_size", 2000),
        chunk_overlap=chk.get("chunk_overlap", 50),
        lowercase=chk.get("lowercase", True),
        strip_newlines=chk.get("strip_newlines", True),
    )
    fp = chunks_fingerprint(chunks)
    print(f"Total chunks created: {len(chunks):,} (fingerprint {fp})")

    if (out_dir / "index.faiss").exists() and (out_dir / "chunks.jsonl").exists():
        old_fp = DenseFaissIndex.read_meta(out_dir).get("chunks_fingerprint")
        if old_fp == fp:
            print(f"Index already exists at {out_dir} and matches these chunks")
            return
        print(f"Index at {out_dir} was built from other chunks ({old_fp} != {fp}); rebuilding")

    ret = cfg["retrieval"]
    idx = DenseFaissIndex(
        embedding_model=ret["embedding_model"],
        metric=ret.get("metric", "l2"),
        normalize_embeddings=ret.get("normalize_embeddings", False),
    )
    idx.build(chunks, index_dir=out_dir, batch_size=args.batch_size, shard_size=args.shard_size)
    print(f"Saved FAISS index to {out_dir}")


if __name__ == "__main__":
    main()
