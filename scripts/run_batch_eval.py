"""Run multiple retrieval or E2E evaluations in a single Python process, reusing heavy indexes & LLM weights.

Why this exists:
- On Google Colab (2 vCPUs, 12.7 GB RAM, Google Drive FUSE), launching 8-10 separate subprocesses
  re-reads 2 GB FAISS + 826 MB `chunks.jsonl` + 414 MB BM25 + 6 GB LLM weights every time.
- `run_batch_eval.py` keeps loaded FAISS/BM25/Reranker/MetricEmbedder/LLM weights in memory across
  consecutive configs and splits whenever their underlying artifact or `(model_id, dtype)` matches,
  while invoking the exact same `evaluate_retrieval` / `evaluate_e2e` functions and provenance hashes
  as `scripts/run_eval.py`.

Usage:
    python scripts/run_batch_eval.py --mode retrieval \\
        --configs configs/e3a_bm25_only.yaml configs/e3_hybrid.yaml configs/e4_rerank.yaml configs/e5_doc_boost.yaml \\
        --splits covered dev

    python scripts/run_batch_eval.py --mode e2e \\
        --configs configs/e5b_retrieval_e2e.yaml configs/e6_instruct_llm.yaml configs/e7_legal_prompt.yaml configs/e8_max_tokens.yaml configs/e9_context_integration.yaml \\
        --splits dev covered
"""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from lawrag.chunking.fixed_size import Chunk
from lawrag.config import METRIC_EMBEDDING_MODEL, get_paths
from lawrag.data.res import load_split
from lawrag.eval.metrics import MetricEmbedder
from lawrag.eval.runner import evaluate_e2e, evaluate_retrieval, load_experiment_config
from lawrag.generation.llm import HuggingFaceGenerator
from lawrag.index.bm25 import BM25_VERSION, BM25Index, bm25_dir_for_config
from lawrag.index.dense_faiss import DenseFaissIndex, index_dir_for_config
from lawrag.retrieval.factory import chunker_version_for_config
from lawrag.retrieval.hybrid import HybridRetriever
from lawrag.retrieval.rerank import CrossEncoderReranker
from lawrag.seed import seed_everything


def _free_gpu() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


class _IndexCache:
    """In-memory cache for DenseFaissIndex, BM25Index, and CrossEncoderReranker across configs."""

    def __init__(self, artifacts_dir: Path):
        self.artifacts_dir = artifacts_dir
        self.dense_dir: Path | None = None
        self.dense_idx: DenseFaissIndex | None = None
        self.bm25_dir: Path | None = None
        self.bm25_idx: BM25Index | None = None
        self.reranker_key: tuple | None = None
        self.reranker: CrossEncoderReranker | None = None

    def offload_gpu(self) -> None:
        """Release encoder & reranker GPU weights once queries are cached (lazy-reloads if ever needed)."""
        if self.dense_idx is not None:
            self.dense_idx._encoder = None
        if self.reranker is not None:
            self.reranker._model = None
        _free_gpu()

    def build_retriever(self, cfg: dict, corpus_dir: Path | None) -> tuple[HybridRetriever, dict]:
        ret = cfg["retrieval"]
        method = ret.get("method", "dense")
        needs_dense = method in ("dense", "hybrid", "hybrid_rerank")
        needs_bm25 = method in ("bm25", "hybrid", "hybrid_rerank")
        provenance: dict = {"chunker_version": chunker_version_for_config(cfg), "retrieval_method": method}

        dense_idx = None
        if needs_dense:
            idx_dir = index_dir_for_config(cfg, self.artifacts_dir)
            if self.dense_dir != idx_dir or self.dense_idx is None:
                self.dense_idx = None
                _free_gpu()
                print(f"[batch] Loading FAISS index: {idx_dir.name}")
                self.dense_idx = DenseFaissIndex.load(idx_dir)
                self.dense_dir = idx_dir
            dense_idx = self.dense_idx
            provenance["index_dir"] = idx_dir.name
            provenance["n_chunks"] = len(dense_idx.chunks)
            provenance["chunks_fingerprint"] = dense_idx.chunks_fingerprint

        bm25_idx = None
        if needs_bm25:
            bdir = bm25_dir_for_config(cfg, self.artifacts_dir)
            if self.bm25_dir != bdir or self.bm25_idx is None:
                bmeta = BM25Index.read_meta(bdir)
                shared = None
                if (
                    self.dense_idx is not None
                    and bmeta.get("chunks_fingerprint") == self.dense_idx.chunks_fingerprint
                    and bmeta.get("n_chunks") == len(self.dense_idx.chunks)
                ):
                    shared = self.dense_idx.chunks
                print(f"[batch] Loading BM25 index: {bdir.name} (shared_chunks={shared is not None})")
                self.bm25_idx = BM25Index.load(bdir, shared_chunks=shared)
                self.bm25_dir = bdir
            bm25_idx = self.bm25_idx
            provenance["bm25_dir"] = bdir.name
            provenance["bm25_version"] = BM25_VERSION
            provenance.setdefault("n_chunks", len(bm25_idx.chunks))
            provenance.setdefault("chunks_fingerprint", bm25_idx.chunks_fingerprint)
            if dense_idx is not None and dense_idx.chunks_fingerprint != bm25_idx.chunks_fingerprint:
                raise RuntimeError("Chunk fingerprint mismatch between FAISS and BM25.")

        reranker = None
        reranker_model = ret.get("reranker_model")
        if reranker_model:
            rkey = (reranker_model, int(ret.get("reranker_batch_size", 32)), int(ret.get("reranker_max_length", 512)))
            if self.reranker_key != rkey or self.reranker is None:
                self.reranker = CrossEncoderReranker(model_name=rkey[0], batch_size=rkey[1], max_length=rkey[2])
                self.reranker_key = rkey
            reranker = self.reranker
            provenance["reranker_model"] = reranker_model

        cdir = corpus_dir if float(ret.get("doc_boost", 0.0)) > 0.0 else None
        retriever = HybridRetriever(
            dense_index=dense_idx,
            bm25_index=bm25_idx,
            reranker=reranker,
            dense_weight=float(ret.get("dense_weight", 1.0 if needs_dense else 0.0)),
            bm25_weight=float(ret.get("bm25_weight", 1.0 if needs_bm25 else 0.0)),
            rrf_k=int(ret.get("rrf_k", 60)),
            candidate_k=int(ret.get("candidate_k", 50)),
            doc_boost=float(ret.get("doc_boost", 0.0)),
            rerank_doc_boost=float(ret.get("rerank_doc_boost", 1.5)),
            corpus_dir=cdir,
            lowercase_query=bool(ret.get("lowercase_query", False)),
        )
        return retriever, provenance


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["retrieval", "e2e"], required=True)
    ap.add_argument("--configs", nargs="+", required=True)
    ap.add_argument("--splits", nargs="+", default=["dev"])
    ap.add_argument("--allow-test", action="store_true")
    args = ap.parse_args()

    for sp in args.splits:
        if sp in ("test", "covered_test") and not args.allow_test:
            raise SystemExit(f"Refusing to run on frozen split '{sp}' without --allow-test (AGENTS.md Rule 2).")

    paths = get_paths().ensure()
    try:
        corpus_dir: Path | None = paths.corpus_dir
    except FileNotFoundError:
        corpus_dir = None

    idx_cache = _IndexCache(paths.artifacts)
    metric_embedder: MetricEmbedder | None = None
    loaded_llm: HuggingFaceGenerator | None = None
    loaded_llm_key: tuple[str, str] | None = None
    e2e_query_cache: dict[tuple[str, str, int], list[tuple[Chunk, float]]] = {}

    for cfg_path in args.configs:
        cfg = load_experiment_config(cfg_path)
        exp_id = cfg["experiment_id"]
        seed_everything(cfg.get("seed", 42))
        retriever, provenance = idx_cache.build_retriever(cfg, corpus_dir=corpus_dir)
        top_k = int(cfg["retrieval"].get("top_k", 5))
        ret_sig = json.dumps({"ret": cfg["retrieval"], "prov": provenance}, sort_keys=True, ensure_ascii=False)

        if args.mode == "retrieval":
            for sp in args.splits:
                summary = evaluate_retrieval(
                    exp_id=exp_id,
                    split_name=sp,
                    retrieve_fn=retriever.retrieve,
                    top_k=max(top_k, 10),
                    results_dir=paths.results,
                    config_dict=cfg,
                    allow_test=args.allow_test,
                    provenance=provenance,
                )
                print(f"\n=== [{exp_id} | {sp}] ===")
                print(json.dumps(summary, ensure_ascii=False, indent=2))
        else:
            gen_cfg = cfg["generation"]
            llm_key = (gen_cfg["model_id"], gen_cfg.get("dtype", "float32"))
            new_llm = HuggingFaceGenerator.from_config(gen_cfg)
            if loaded_llm is not None and loaded_llm_key == llm_key and loaded_llm._model is not None:
                # Reuse already-loaded weights & tokenizer across single-factor prompt/length/context configs
                new_llm._tokenizer = loaded_llm._tokenizer
                new_llm._model = loaded_llm._model
                loaded_llm = new_llm
            else:
                if loaded_llm is not None:
                    loaded_llm._model = None
                    loaded_llm._tokenizer = None
                    loaded_llm = None
                    _free_gpu()
                loaded_llm = new_llm
                loaded_llm_key = llm_key

            def _cached_retrieve(q: str, k: int) -> list[tuple[Chunk, float]]:
                ck = (ret_sig, q, k)
                if ck not in e2e_query_cache:
                    e2e_query_cache[ck] = retriever.retrieve(q, k)
                return e2e_query_cache[ck]

            # Pre-populate retrieval cache for all requested splits first, then offload retrieval GPU models
            # so 100% of GPU VRAM is dedicated to LLM generation (zero allocator pressure even in fp32 / 768 tok).
            any_retrieved = False
            for sp in args.splits:
                sp_df = load_split(sp)
                missing_qs = [str(q) for q in sp_df["question"].tolist() if (ret_sig, str(q), top_k) not in e2e_query_cache]
                if missing_qs:
                    print(f"[batch] Pre-retrieving {len(missing_qs)} queries for split '{sp}'...")
                    for q in missing_qs:
                        e2e_query_cache[(ret_sig, q, top_k)] = retriever.retrieve(q, top_k)
                    any_retrieved = True
            if any_retrieved:
                idx_cache.offload_gpu()

            for sp in args.splits:
                if metric_embedder is None:
                    metric_embedder = MetricEmbedder(METRIC_EMBEDDING_MODEL)
                summary = evaluate_e2e(
                    exp_id=exp_id,
                    split_name=sp,
                    retrieve_fn=_cached_retrieve,
                    generate_fn=loaded_llm.generate_one,
                    top_k=top_k,
                    results_dir=paths.results,
                    config_dict=cfg,
                    metric_embedder=metric_embedder,
                    allow_test=args.allow_test,
                    provenance=provenance,
                )
                _free_gpu()
                print(f"\n=== [{exp_id} | {sp}] ===")
                print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
