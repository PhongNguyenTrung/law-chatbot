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

from lawrag.data.corpus import normalize_doc_id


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
