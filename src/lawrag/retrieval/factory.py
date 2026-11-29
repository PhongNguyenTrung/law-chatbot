"""Factory helpers to build chunks and retrievers directly from an experiment YAML config.

Keeps `scripts/build_index.py` and `scripts/run_eval.py` thin and consistent across E0..E9.
"""

from __future__ import annotations

from pathlib import Path

from lawrag.chunking.fixed_size import CHUNKER_VERSION, Chunk, build_baseline_chunks
from lawrag.chunking.legal_structure import LEGAL_CHUNKER_VERSION, build_legal_chunks
from lawrag.config import get_paths
from lawrag.index.bm25 import BM25_VERSION, BM25Index, bm25_dir_for_config
from lawrag.index.dense_faiss import DenseFaissIndex, index_dir_for_config
from lawrag.retrieval.hybrid import HybridRetriever
from lawrag.retrieval.rerank import CrossEncoderReranker


def chunker_version_for_config(cfg: dict) -> str:
    method = cfg["chunking"]["method"]
    if method == "legal_structure":
        return f"legal_v{LEGAL_CHUNKER_VERSION}"
    return f"fixed_v{CHUNKER_VERSION}"


def build_chunks_for_config(cfg: dict, corpus_dir: str | Path) -> list[Chunk]:
    chk = cfg["chunking"]
    method = chk["method"]
    if method == "legal_structure":
        return build_legal_chunks(
            corpus_dir,
            max_words=int(chk.get("max_words", 200)),
            overlap_words=int(chk.get("overlap_words", 25)),
            add_prefix=bool(chk.get("add_prefix", True)),
        )
    return build_baseline_chunks(
        corpus_dir,
        chunk_size=int(chk.get("chunk_size", 2000)),
        chunk_overlap=int(chk.get("chunk_overlap", 50)),
        lowercase=bool(chk.get("lowercase", True)),
        strip_newlines=bool(chk.get("strip_newlines", True)),
    )


def load_retriever_for_config(
    cfg: dict, artifacts_dir: Path | None = None, corpus_dir: Path | None = None
) -> tuple[HybridRetriever, dict]:
    """Load the Dense and/or BM25 indexes + optional Cross-Encoder reranker declared in `cfg`."""
    paths = get_paths()
    adir = artifacts_dir or paths.artifacts
    ret = cfg["retrieval"]
    method = ret.get("method", "dense")

    dense_idx = None
    bm25_idx = None
    provenance: dict = {"chunker_version": chunker_version_for_config(cfg), "retrieval_method": method}

    needs_dense = method in ("dense", "hybrid", "hybrid_rerank")
    needs_bm25 = method in ("bm25", "hybrid", "hybrid_rerank")

    if needs_dense:
        idx_dir = index_dir_for_config(cfg, adir)
        if not (idx_dir / "index.faiss").exists():
            raise FileNotFoundError(
                f"FAISS index not found at {idx_dir}. Run `python scripts/build_index.py --config <cfg>` first."
            )
        dense_idx = DenseFaissIndex.load(idx_dir)
        provenance["index_dir"] = idx_dir.name
        provenance["n_chunks"] = len(dense_idx.chunks)
        provenance["chunks_fingerprint"] = dense_idx.chunks_fingerprint

    if needs_bm25:
        bdir = bm25_dir_for_config(cfg, adir)
        if not (bdir / "bm25_meta.json").exists():
            raise FileNotFoundError(
                f"BM25 index not found at {bdir}. Run `python scripts/build_index.py --config <cfg>` first."
            )
        bmeta = BM25Index.read_meta(bdir)
        can_share = (
            dense_idx is not None
            and bmeta.get("chunks_fingerprint") == dense_idx.chunks_fingerprint
            and bmeta.get("n_chunks") == len(dense_idx.chunks)
        )
        bm25_idx = BM25Index.load(bdir, shared_chunks=dense_idx.chunks if can_share else None)
        provenance["bm25_dir"] = bdir.name
        provenance["bm25_version"] = BM25_VERSION
        provenance.setdefault("n_chunks", len(bm25_idx.chunks))
        provenance.setdefault("chunks_fingerprint", bm25_idx.chunks_fingerprint)
        if dense_idx is not None and dense_idx.chunks_fingerprint != bm25_idx.chunks_fingerprint:
            raise RuntimeError(
                f"Chunk fingerprint mismatch between FAISS ({dense_idx.chunks_fingerprint}) "
                f"and BM25 ({bm25_idx.chunks_fingerprint}). Rebuild indexes from the same chunker."
            )

    reranker = None
    reranker_model = ret.get("reranker_model")
    if reranker_model:
        reranker = CrossEncoderReranker(
            model_name=reranker_model,
            batch_size=int(ret.get("reranker_batch_size", 32)),
            max_length=int(ret.get("reranker_max_length", 512)),
        )
        provenance["reranker_model"] = reranker_model

    cdir = corpus_dir
    if cdir is None and float(ret.get("doc_boost", 0.0)) > 0.0:
        try:
            cdir = paths.corpus_dir
        except FileNotFoundError:
            cdir = None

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
