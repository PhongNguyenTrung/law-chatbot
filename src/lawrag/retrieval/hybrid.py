"""Hybrid retrieval combining Dense FAISS, Sparse BM25, Weighted RRF, and DocID Metadata Boost (ADR-0002).

System-boundary safe: uses ONLY `lawrag.data.corpus` and `lawrag.retrieval.doc_filter`.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Callable

from lawrag.chunking.fixed_size import Chunk
from lawrag.retrieval.doc_filter import extract_query_doc_ids


def reciprocal_rank_fusion(
    ranked_lists: list[list[tuple[Chunk, float]]],
    weights: list[float] | None = None,
    rrf_k: int = 60,
    top_k: int = 50,
) -> list[tuple[Chunk, float]]:
    """Fuse multiple ranked `(Chunk, score)` lists by chunk_id using Weighted RRF."""
    if not ranked_lists:
        return []
    ws = weights if weights is not None else [1.0] * len(ranked_lists)
    assert len(ws) == len(ranked_lists)

    scores: dict[int, float] = defaultdict(float)
    chunk_by_id: dict[int, Chunk] = {}

    for rlist, w in zip(ranked_lists, ws):
        if w <= 0.0:
            continue
        for rank, (chunk, _raw_score) in enumerate(rlist, start=1):
            cid = chunk.chunk_id
            chunk_by_id[cid] = chunk
            scores[cid] += w / (rrf_k + rank)

    ordered = sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:top_k]
    return [(chunk_by_id[cid], float(sc)) for cid, sc in ordered]


def boost_by_doc_id(
    candidates: list[tuple[Chunk, float]],
    query_doc_ids: set[str],
    boost_value: float = 0.05,
    extra_chunks_by_doc: dict[str, list[Chunk]] | None = None,
    max_extra_per_doc: int = 5,
) -> list[tuple[Chunk, float]]:
    """Add a score bonus to chunks whose `doc_id` or `header_id` matches a doc ID mentioned in the query.

    If `extra_chunks_by_doc` is supplied and a query-mentioned `doc_id` did not appear in `candidates`,
    injects up to `max_extra_per_doc` chunks from that document so downstream rerankers can inspect them.
    """
    if not query_doc_ids or boost_value <= 0.0:
        return candidates

    boosted: dict[int, tuple[Chunk, float]] = {}
    matched_docs: set[str] = set()
    for chunk, score in candidates:
        c_ids = {i for i in (chunk.doc_id, chunk.header_id) if i}
        hit = c_ids & query_doc_ids
        if hit:
            matched_docs.update(hit)
            boosted[chunk.chunk_id] = (chunk, float(score) + boost_value)
        else:
            boosted[chunk.chunk_id] = (chunk, float(score))

    if extra_chunks_by_doc:
        for did in sorted(query_doc_ids - matched_docs):
            for chunk in extra_chunks_by_doc.get(did, [])[:max_extra_per_doc]:
                if chunk.chunk_id not in boosted:
                    boosted[chunk.chunk_id] = (chunk, boost_value * 0.8)

    return sorted(boosted.values(), key=lambda x: (-x[1], x[0].chunk_id))


class HybridRetriever:
    """Unified retriever supporting dense-only, bm25-only, hybrid RRF, doc-id boost, and reranking."""

    def __init__(
        self,
        dense_index=None,
        bm25_index=None,
        reranker=None,
        dense_weight: float = 1.0,
        bm25_weight: float = 1.0,
        rrf_k: int = 60,
        candidate_k: int = 50,
        doc_boost: float = 0.0,
        corpus_dir: str | Path | None = None,
        lowercase_query: bool = False,
    ):
        self.dense_index = dense_index
        self.bm25_index = bm25_index
        self.reranker = reranker
        self.dense_weight = dense_weight
        self.bm25_weight = bm25_weight
        self.rrf_k = rrf_k
        self.candidate_k = candidate_k
        self.doc_boost = doc_boost
        self.corpus_dir = corpus_dir
        self.lowercase_query = lowercase_query

        # Build lightweight doc_id -> chunks index for E5 metadata injection when doc_boost > 0.
        self._chunks_by_doc: dict[str, list[Chunk]] = {}
        if self.doc_boost > 0.0:
            source_chunks = (
                self.dense_index.chunks
                if self.dense_index is not None
                else (self.bm25_index.chunks if self.bm25_index is not None else [])
            )
            for c in source_chunks:
                for key in dict.fromkeys(k for k in (c.doc_id, c.header_id) if k):
                    self._chunks_by_doc.setdefault(key, []).append(c)

    def retrieve(self, query: str, top_k: int = 5) -> list[tuple[Chunk, float]]:
        q_dense = query.lower() if self.lowercase_query else query
        fetch_k = max(self.candidate_k, top_k)

        ranked_lists: list[list[tuple[Chunk, float]]] = []
        weights: list[float] = []

        if self.dense_index is not None and self.dense_weight > 0.0:
            ranked_lists.append(self.dense_index.search(q_dense, top_k=fetch_k))
            weights.append(self.dense_weight)

        if self.bm25_index is not None and self.bm25_weight > 0.0:
            ranked_lists.append(self.bm25_index.search(query, top_k=fetch_k))
            weights.append(self.bm25_weight)

        if not ranked_lists:
            raise RuntimeError("HybridRetriever requires at least one of dense_index or bm25_index.")

        if len(ranked_lists) == 1 and self.doc_boost <= 0.0 and self.reranker is None:
            return ranked_lists[0][:top_k]

        if len(ranked_lists) == 1:
            candidates = ranked_lists[0][:fetch_k]
        else:
            candidates = reciprocal_rank_fusion(ranked_lists, weights=weights, rrf_k=self.rrf_k, top_k=fetch_k)

        if self.doc_boost > 0.0:
            q_doc_ids = extract_query_doc_ids(query, corpus_dir=self.corpus_dir)
            if q_doc_ids:
                candidates = boost_by_doc_id(
                    candidates,
                    query_doc_ids=q_doc_ids,
                    boost_value=self.doc_boost,
                    extra_chunks_by_doc=self._chunks_by_doc,
                )[:fetch_k]

        if self.reranker is not None:
            reranked = self.reranker.rerank(query, [c for c, _ in candidates], top_k=top_k)
            if self.doc_boost > 0.0:
                q_doc_ids = extract_query_doc_ids(query, corpus_dir=self.corpus_dir)
                if q_doc_ids:
                    # Mild post-rerank boost so exact document citations stay at the top
                    reranked = boost_by_doc_id(reranked, query_doc_ids=q_doc_ids, boost_value=self.doc_boost * 10.0)
            return reranked[:top_k]

        return candidates[:top_k]
