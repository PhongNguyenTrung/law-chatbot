"""Document-level retrieval metrics (Hit@k, Recall@k, MRR@k).

Given the list of retrieved `doc_id`s for a query (ordered from rank 1 to K,
with consecutive or duplicate chunks from the same document deduplicated while
preserving first-seen rank order) and the set of ground-truth target `doc_id`s,
computes:
- Hit@k:    1.0 if at least one target doc_id appears in the top-k unique retrieved docs
- Recall@k: fraction of target doc_ids that appear in the top-k unique retrieved docs
- MRR@k:    1 / rank of the first relevant doc_id within top-k (0.0 if none)
"""

from __future__ import annotations

from typing import Iterable

from lawrag.chunking.fixed_size import Chunk
from lawrag.data.corpus import CorpusDoc
from lawrag.data.labels import match_citation, normalize_doc_id


def unique_ranked_doc_ids(doc_ids: Iterable[str]) -> list[str]:
    """Normalize and deduplicate retrieved doc_ids while preserving first-seen rank."""
    seen: set[str] = set()
    ordered: list[str] = []
    for d in doc_ids:
        if not d:
            continue
        nd = normalize_doc_id(d)
        if nd and nd not in seen:
            seen.add(nd)
            ordered.append(nd)
    return ordered


def chunk_matches_targets(
    chunk: Chunk,
    target_doc_ids: set[str],
    qa_text: str = "",
    alias_ids: set[str] | None = None,
) -> str | None:
    """Return the matched target `doc_id` if `chunk` is a verified match for one of `target_doc_ids`, else None.

    Checks both the filename-derived `chunk.doc_id` and the header `"Số:"` `chunk.header_id`
    (just like `build_corpus_docs_by_id`), then applies `lawrag.data.labels.match_citation` exactly
    as the `covered` split was built, so that a different document sharing a year-less or local
    `-UBND`/`-HĐND` number is never counted as a hit. A file with no header year or no place is
    therefore rejected for such IDs, just as `match_citation` rejects it when building labels.
    """
    cand_ids = [normalize_doc_id(i) for i in dict.fromkeys(x for x in (chunk.doc_id, chunk.header_id) if x)]
    matching_ids = [nd for nd in cand_ids if nd in target_doc_ids]
    if not matching_ids:
        return None
    for nd in matching_ids:
        if not qa_text:
            return nd
        doc = CorpusDoc(
            filename=chunk.filename or f"{nd}.txt",
            doc_id=nd,
            header_id=normalize_doc_id(chunk.header_id) if chunk.header_id else nd,
            year=chunk.year,
            place=chunk.place,
        )
        from_alias = bool(alias_ids and nd in alias_ids)
        if match_citation(nd, qa_text, {nd: [doc]}, from_alias=from_alias):
            return nd
    return None


def ranked_document_keys(
    retrieved_chunks: Iterable[Chunk],
    target_doc_ids: Iterable[str],
    qa_text: str = "",
    alias_ids: Iterable[str] = (),
) -> list[tuple[str, str | None]]:
    """Collapse ranked chunks into ranked unique documents as (key, matched_target) pairs.

    `matched_target` is the verified target `doc_id` matched by that document, or None. Documents
    are deduplicated by matched target ID, or by `doc_id::filename` for non-matching ones, while
    preserving first-seen rank. `key` is that dedup key, so a log of keys reproduces the scores.
    """
    targets = {normalize_doc_id(t) for t in target_doc_ids if t}
    alias_set = {normalize_doc_id(a) for a in alias_ids if a}
    seen_doc_keys: set[str] = set()
    ranked: list[tuple[str, str | None]] = []
    for c in retrieved_chunks:
        nd = normalize_doc_id(c.doc_id)
        if not nd:
            continue
        matched = chunk_matches_targets(c, targets, qa_text=qa_text, alias_ids=alias_set)
        key = matched if matched else f"{nd}::{c.filename}"
        if key not in seen_doc_keys:
            seen_doc_keys.add(key)
            ranked.append((key, matched))
    return ranked


def rank_retrieved_documents(
    retrieved_chunks: Iterable[Chunk],
    target_doc_ids: Iterable[str],
    qa_text: str = "",
    alias_ids: Iterable[str] = (),
) -> list[str | None]:
    """Element r is the verified target matched by the document at rank r+1, or None."""
    return [m for _, m in ranked_document_keys(retrieved_chunks, target_doc_ids, qa_text, alias_ids)]


def score_retrieval_chunks_single(
    retrieved_chunks: Iterable[Chunk],
    target_doc_ids: Iterable[str],
    qa_text: str = "",
    alias_ids: Iterable[str] = (),
    ks: tuple[int, ...] = (1, 5, 10),
) -> dict[str, float]:
    """Score retrieved `Chunk`s for one query, verifying issue year / province on each hit.

    k counts unique documents, not chunks. Callers that want document-level Hit@k must pass
    enough chunks to cover k unique documents (see `lawrag.eval.runner.retrieve_top_documents`).
    """
    targets = {normalize_doc_id(t) for t in target_doc_ids if t}
    ranked_matched_targets = rank_retrieved_documents(retrieved_chunks, targets, qa_text, alias_ids)

    out: dict[str, float] = {}
    if not targets:
        for k in ks:
            out[f"Hit@{k}"] = 0.0
            out[f"Recall@{k}"] = 0.0
            out[f"MRR@{k}"] = 0.0
        return out

    for k in ks:
        topk = ranked_matched_targets[:k]
        hits = [m for m in topk if m is not None]
        out[f"Hit@{k}"] = 1.0 if hits else 0.0
        out[f"Recall@{k}"] = len(set(hits)) / len(targets)
        rr = 0.0
        for rank_idx, m in enumerate(topk, start=1):
            if m is not None:
                rr = 1.0 / rank_idx
                break
        out[f"MRR@{k}"] = rr
    return out


def score_retrieval_single(
    retrieved_doc_ids: Iterable[str],
    target_doc_ids: Iterable[str],
    ks: tuple[int, ...] = (1, 5, 10),
) -> dict[str, float]:
    targets = {normalize_doc_id(t) for t in target_doc_ids if t}
    ranked = unique_ranked_doc_ids(retrieved_doc_ids)
    out: dict[str, float] = {}
    if not targets:
        for k in ks:
            out[f"Hit@{k}"] = 0.0
            out[f"Recall@{k}"] = 0.0
            out[f"MRR@{k}"] = 0.0
        return out

    for k in ks:
        topk = ranked[:k]
        hits = [d for d in topk if d in targets]
        out[f"Hit@{k}"] = 1.0 if hits else 0.0
        out[f"Recall@{k}"] = len(set(hits)) / len(targets)
        rr = 0.0
        for rank_idx, d in enumerate(topk, start=1):
            if d in targets:
                rr = 1.0 / rank_idx
                break
        out[f"MRR@{k}"] = rr
    return out


def score_retrieval_batch(
    retrieved_lists: list[list[str]],
    target_lists: list[list[str]],
    ks: tuple[int, ...] = (1, 5, 10),
) -> tuple[list[dict[str, float]], dict[str, float]]:
    """Score a batch of queries; returns (per_query_rows, macro_mean_over_labeled_queries)."""
    assert len(retrieved_lists) == len(target_lists)
    rows = [score_retrieval_single(r, t, ks=ks) for r, t in zip(retrieved_lists, target_lists)]
    labeled_rows = [row for row, t in zip(rows, target_lists) if any(t)]
    if not labeled_rows:
        summary = {k: 0.0 for k in (rows[0].keys() if rows else [])}
    else:
        keys = list(labeled_rows[0].keys())
        summary = {k: float(sum(r[k] for r in labeled_rows) / len(labeled_rows)) for k in keys}
    summary["n_queries"] = len(retrieved_lists)
    summary["n_labeled"] = len(labeled_rows)
    return rows, summary
