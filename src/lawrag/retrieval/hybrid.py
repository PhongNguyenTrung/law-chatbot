"""Hybrid retrieval combining Dense FAISS, Sparse BM25, Weighted RRF, and DocID Metadata Boost (ADR-0002).

Design guarantees:
1. **Strict Prefix Invariance & Single-Pass Reranking**: Stage-1 + DocID Boost + Cross-Encoder Reranking
   always operate on a fixed `candidate_k` pool (e.g. 50) and cache the last query's ranked head.
   When `retrieve_top_documents` over-fetches `top_k > candidate_k` to count 10 unique documents,
   the top-`candidate_k` ranking is 100% invariant and the Cross-Encoder never runs on > `candidate_k` chunks.
2. **Year-Verified & Query-Scored DocID Boost**: When boosting or injecting chunks from a document
   explicitly cited in the query, checks issue-year compatibility (`145/QĐ-TTg năm 2024` never boosts
   a 2016 file) and ranks injected chunks by lexical query overlap instead of taking preamble chunks.

System-boundary safe: uses ONLY `lawrag.data.corpus` and `lawrag.retrieval.doc_filter`.
"""

from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from pathlib import Path

from lawrag.chunking.fixed_size import Chunk
from lawrag.retrieval.doc_filter import build_law_title_entries_from_chunks, extract_query_doc_hints

_SIMPLE_WORD_RE = re.compile(r"\w+", re.UNICODE)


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


def _chunk_matches_doc_hints(chunk: Chunk, doc_hints: dict[str, int | None]) -> bool:
    for cid in (chunk.doc_id, chunk.header_id):
        if cid and cid in doc_hints:
            req_year = doc_hints[cid]
            if req_year is not None and chunk.year is not None and chunk.year != req_year:
                continue
            return True
    return False


def _lexical_overlap_score(query_terms: set[str], text: str) -> int:
    if not query_terms:
        return 0
    doc_terms = set(_SIMPLE_WORD_RE.findall(unicodedata.normalize("NFC", text).lower()))
    return len(query_terms & doc_terms)


def boost_by_doc_id(
    candidates: list[tuple[Chunk, float]],
    query_doc_ids: set[str] | dict[str, int | None],
    boost_value: float = 0.015,
    extra_chunks_by_doc: dict[str, list[Chunk]] | None = None,
    max_extra_per_doc: int = 5,
    query_text: str = "",
) -> list[tuple[Chunk, float]]:
    """Add a score bonus to chunks matching `query_doc_ids` (with optional year check) and inject top lexical matches."""
    if not query_doc_ids or boost_value <= 0.0:
        return candidates

    hints: dict[str, int | None] = (
        query_doc_ids if isinstance(query_doc_ids, dict) else {d: None for d in query_doc_ids}
    )

    boosted: dict[int, tuple[Chunk, float]] = {}
    matched_counts: dict[str, int] = defaultdict(int)
    for chunk, score in candidates:
        if _chunk_matches_doc_hints(chunk, hints):
            boosted[chunk.chunk_id] = (chunk, float(score) + boost_value)
            for cid in (chunk.doc_id, chunk.header_id):
                if cid in hints:
                    matched_counts[cid] += 1
        else:
            boosted[chunk.chunk_id] = (chunk, float(score))

    if extra_chunks_by_doc:
        q_terms = {
            w for w in _SIMPLE_WORD_RE.findall(unicodedata.normalize("NFC", query_text).lower()) if len(w) >= 2
        }
        for did, req_year in sorted(hints.items()):
            if matched_counts[did] >= max_extra_per_doc:
                continue
            pool = [
                c
                for c in extra_chunks_by_doc.get(did, [])
                if c.chunk_id not in boosted
                and (req_year is None or c.year is None or c.year == req_year)
            ]
            if q_terms and len(pool) > max_extra_per_doc:
                pool.sort(key=lambda c: (-_lexical_overlap_score(q_terms, c.text), c.chunk_id))
            needed = max_extra_per_doc - matched_counts[did]
            for rank_idx, chunk in enumerate(pool[:needed], start=1):
                # Injected chunks sit just below already-retrieved boosted chunks so reranker sees them
                boosted[chunk.chunk_id] = (chunk, boost_value * (0.9 / (1.0 + 0.05 * rank_idx)))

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
        rerank_doc_boost: float = 1.5,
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
        self.rerank_doc_boost = rerank_doc_boost
        self.corpus_dir = corpus_dir
        self.lowercase_query = lowercase_query
        self._last_head_cache: tuple[str, list[tuple[Chunk, float]]] | None = None

        self._chunks_by_doc: dict[str, list[Chunk]] = {}
        self._fallback_law_entries: tuple[tuple[str, str, int], ...] = ()
        if self.doc_boost > 0.0:
            source_chunks = (
                self.dense_index.chunks
                if self.dense_index is not None
                else (self.bm25_index.chunks if self.bm25_index is not None else [])
            )
            for c in source_chunks:
                for key in dict.fromkeys(k for k in (c.doc_id, c.header_id) if k):
                    self._chunks_by_doc.setdefault(key, []).append(c)
            if self.corpus_dir is None or not Path(self.corpus_dir).exists():
                self._fallback_law_entries = build_law_title_entries_from_chunks(self._chunks_by_doc)

    def _stage1(self, query: str, fetch_k: int) -> list[tuple[Chunk, float]]:
        q_dense = query.lower() if self.lowercase_query else query
        has_dense = self.dense_index is not None and self.dense_weight > 0.0
        has_bm25 = self.bm25_index is not None and self.bm25_weight > 0.0
        if not has_dense and not has_bm25:
            raise RuntimeError("HybridRetriever requires at least one of dense_index or bm25_index.")

        # Per ADR-0002: when fusing both Dense and BM25, fetch a wider per-branch pool (at least 100
        # or 2x fetch_k) before RRF truncation so chunks ranked 51..100 in one branch still contribute.
        branch_k = max(fetch_k * 2, 100) if (has_dense and has_bm25) else fetch_k
        ranked_lists: list[list[tuple[Chunk, float]]] = []
        weights: list[float] = []

        if has_dense:
            ranked_lists.append(self.dense_index.search(q_dense, top_k=branch_k))
            weights.append(self.dense_weight)

        if has_bm25:
            ranked_lists.append(self.bm25_index.search(query, top_k=branch_k))
            weights.append(self.bm25_weight)

        if len(ranked_lists) == 1:
            return ranked_lists[0][:fetch_k]
        return reciprocal_rank_fusion(ranked_lists, weights=weights, rrf_k=self.rrf_k, top_k=fetch_k)

    def _retrieve_head(self, query: str) -> list[tuple[Chunk, float]]:
        """Compute (and 1-query cache) the canonical top-`candidate_k` ranking."""
        if self._last_head_cache is not None and self._last_head_cache[0] == query:
            return self._last_head_cache[1]

        candidates = self._stage1(query, fetch_k=self.candidate_k)
        doc_hints = (
            extract_query_doc_hints(query, corpus_dir=self.corpus_dir, fallback_entries=self._fallback_law_entries)
            if self.doc_boost > 0.0
            else {}
        )

        if doc_hints:
            candidates = boost_by_doc_id(
                candidates,
                query_doc_ids=doc_hints,
                boost_value=self.doc_boost,
                extra_chunks_by_doc=self._chunks_by_doc,
                query_text=query,
            )[: self.candidate_k]

        if self.reranker is not None and candidates:
            head = self.reranker.rerank(query, [c for c, _ in candidates], top_k=len(candidates))
            if doc_hints and self.rerank_doc_boost > 0.0:
                head = boost_by_doc_id(head, query_doc_ids=doc_hints, boost_value=self.rerank_doc_boost)
        else:
            head = candidates

        self._last_head_cache = (query, head)
        return head

    def retrieve(self, query: str, top_k: int = 5) -> list[tuple[Chunk, float]]:
        # Fast path for pure single-index retrieval without boost or reranker (e.g. E0, E1, E2, E3a).
        n_active = int(self.dense_index is not None and self.dense_weight > 0.0) + int(
            self.bm25_index is not None and self.bm25_weight > 0.0
        )
        if n_active == 0:
            raise RuntimeError("HybridRetriever requires at least one of dense_index or bm25_index.")
        if n_active == 1 and self.doc_boost <= 0.0 and self.reranker is None:
            return self._stage1(query, fetch_k=top_k)[:top_k]

        head = self._retrieve_head(query)
        if top_k <= len(head):
            return head[:top_k]

        # Over-fetching path (used only by `retrieve_top_documents` when `head` has < 10 unique docs):
        # preserve `head` verbatim at ranks 1..len(head) and append unseen Stage-1 chunks after it.
        seen_ids = {c.chunk_id for c, _ in head}
        min_head_score = head[-1][1] if head else 0.0
        tail_candidates = self._stage1(query, fetch_k=top_k)
        combined = list(head)
        for offset, (chunk, _sc) in enumerate(tail_candidates, start=1):
            if chunk.chunk_id not in seen_ids:
                seen_ids.add(chunk.chunk_id)
                combined.append((chunk, float(min_head_score - 1e-4 * offset)))
                if len(combined) >= top_k:
                    break
        return combined[:top_k]
