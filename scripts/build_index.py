"""Build Dense FAISS and/or Sparse BM25 indexes for a given experiment config YAML.

Usage:
    python scripts/build_index.py --config configs/e1_legal_chunk.yaml [--batch-size 256]
    python scripts/build_index.py --config configs/e3a_bm25_only.yaml
"""

from __future__ import annotations

import argparse
import json

from lawrag.config import get_paths
from lawrag.eval.runner import load_experiment_config
from lawrag.index.bm25 import BM25Index, bm25_dir_for_config
from lawrag.index.dense_faiss import DenseFaissIndex, chunks_fingerprint, index_dir_for_config
from lawrag.retrieval.factory import build_chunks_for_config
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
    ret = cfg["retrieval"]
    method = ret.get("method", "dense")
    needs_dense = method in ("dense", "hybrid", "hybrid_rerank")
    needs_bm25 = method in ("bm25", "hybrid", "hybrid_rerank")

    print(f"Chunking corpus at {paths.corpus_dir} with {cfg['chunking']}...")
    chunks = build_chunks_for_config(cfg, paths.corpus_dir)
    fp = chunks_fingerprint(chunks)
    print(f"Total chunks created: {len(chunks):,} (fingerprint {fp})")

    if needs_dense:
        out_dir = index_dir_for_config(cfg, paths.artifacts)
        skip = False
        if (out_dir / "index.faiss").exists() and (out_dir / "chunks.jsonl").exists():
            old_fp = DenseFaissIndex.read_meta(out_dir).get("chunks_fingerprint")
            if old_fp == fp:
                print(f"FAISS index already exists at {out_dir} and matches these chunks")
                skip = True
            else:
                print(f"FAISS index at {out_dir} was built from other chunks ({old_fp} != {fp}); rebuilding")
        if not skip:
            idx = DenseFaissIndex(
                embedding_model=ret["embedding_model"],
                metric=ret.get("metric", "l2"),
                normalize_embeddings=bool(ret.get("normalize_embeddings", False)),
                word_segment=bool(ret.get("word_segment_dense", False)),
            )
            idx.build(chunks, index_dir=out_dir, batch_size=args.batch_size, shard_size=args.shard_size)
            print(f"Saved FAISS index to {out_dir}")

    if needs_bm25:
        bdir = bm25_dir_for_config(cfg, paths.artifacts)
        skip_bm25 = False
        has_bm25_payload = (bdir / "bm25s_data" / "vocab.index.json").exists() or (bdir / "bm25_py.pkl").exists()
        if (bdir / "bm25_meta.json").exists() and (bdir / "chunks.jsonl").exists() and has_bm25_payload:
            old_fp = json.loads((bdir / "bm25_meta.json").read_text(encoding="utf-8")).get("chunks_fingerprint")
            if old_fp == fp:
                print(f"BM25 index already exists at {bdir} and matches these chunks")
                skip_bm25 = True
        if not skip_bm25:
            bm25 = BM25Index(
                k1=float(ret.get("bm25_k1", 1.5)),
                b=float(ret.get("bm25_b", 0.75)),
                use_pyvi=bool(ret.get("bm25_use_pyvi", True)),
            )
            bm25.build(chunks, index_dir=bdir)
            print(f"Saved BM25 index ({bm25._backend}) to {bdir}")


if __name__ == "__main__":
    main()
