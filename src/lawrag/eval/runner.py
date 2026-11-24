"""Experiment evaluation runner with per-question checkpointing and metadata logging.

Supports:
1. Retrieval-only evaluation (`mode="retrieval"`): fast, no LLM required, scores
   document-level `Hit@1, Hit@5, Hit@10, MRR@10` on `covered` (69 tuning questions) or
   `dev` (100 questions). k counts unique documents: chunks are over-fetched until k unique
   documents are ranked.
2. Full End-to-End RAG evaluation (`mode="e2e"`): runs retrieval + LLM generation,
   checkpoints each row to `<results_dir>/<exp_id>_<split>_predictions.csv` so an
   interrupted Colab session resumes seamlessly, and computes the 5 Baseline metrics
   using the fixed `keepitreal/vietnamese-sbert` metric embedder. Its retrieval columns
   (`ctx_Hit@1`, `ctx_Hit@k`, `ctx_MRR@k`) are measured on the documents of the `top_k`
   chunks actually given to the LLM, so they are not the document-level Hit@k of mode 1.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import pandas as pd
import yaml
from tqdm import tqdm

from lawrag.chunking.fixed_size import Chunk
from lawrag.config import METRIC_EMBEDDING_MODEL, PROJECT_ROOT, get_paths
from lawrag.data.res import COVERED_SPLITS, load_split
from lawrag.eval.metrics import METRIC_NAMES, MetricEmbedder, score_all
from lawrag.eval.retrieval_metrics import (
    rank_retrieved_documents,
    ranked_document_keys,
    score_retrieval_chunks_single,
)
from lawrag.seed import seed_everything


def _git_commit() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT, stderr=subprocess.DEVNULL)
        return out.decode().strip()
    except Exception:
        return "unknown"


def load_experiment_config(config_path: str | Path) -> dict:
    p = Path(config_path)
    return yaml.safe_load(p.read_text(encoding="utf-8"))


FROZEN_TEST_SPLITS = ("test", "covered_test")
MAX_CHUNK_FETCH = 2000


def retrieve_top_documents(
    retrieve_fn: Callable[[str, int], list[tuple[Chunk, float]]],
    question: str,
    n_docs: int,
    targets: list[str],
    qa_text: str,
    alias_ids: list[str],
) -> list[Chunk]:
    """Fetch ranked chunks until they cover `n_docs` unique documents (or the index runs out).

    Document uniqueness follows `rank_retrieved_documents`, the same rule used for scoring.
    """
    k = max(n_docs, 10)
    while True:
        chunks = [c for c, _ in retrieve_fn(question, k)]
        n_unique = len(rank_retrieved_documents(chunks, targets, qa_text, alias_ids))
        if n_unique >= n_docs or len(chunks) < k or k >= MAX_CHUNK_FETCH:
            return chunks
        k = min(k * 4, MAX_CHUNK_FETCH)


def _config_hash(config_dict: dict | None, top_k: int, provenance: dict | None) -> str:
    """Hash of everything that changes predictions: YAML config, top_k and the index provenance
    (index dir name, chunk fingerprint, CHUNKER_VERSION). The git commit is recorded but not hashed,
    so a docs-only commit does not invalidate a half-finished GPU run."""
    payload = json.dumps(
        {"config": config_dict or {}, "top_k": top_k, "provenance": provenance or {}}, sort_keys=True, ensure_ascii=False
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _atomic_write_csv(df: pd.DataFrame, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def _chunks_to_json(chunks: list[Chunk]) -> str:
    return json.dumps(
        [
            {
                "chunk_id": c.chunk_id,
                "doc_id": c.doc_id,
                "filename": c.filename,
                "text": "",
                "section": c.section,
                "header_id": c.header_id,
                "year": c.year,
                "place": c.place,
            }
            for c in chunks
        ],
        ensure_ascii=False,
    )


def _check_split_access(split_name: str, allow_test: bool) -> None:
    if split_name in FROZEN_TEST_SPLITS and not allow_test:
        raise PermissionError(
            f"Refusing to evaluate on frozen split '{split_name}' without allow_test=True (AGENTS.md Rule 2)."
        )


def evaluate_retrieval(
    exp_id: str,
    split_name: str,
    retrieve_fn: Callable[[str, int], list[tuple[Chunk, float]]],
    top_k: int = 10,
    results_dir: str | Path | None = None,
    config_dict: dict | None = None,
    allow_test: bool = False,
    provenance: dict | None = None,
) -> dict:
    """Run retrieval evaluation on `split_name` ('covered', 'dev', 'test', or 'covered_test') and save CSV + summary JSON.

    Hit@k / MRR@k count the top-k unique documents (k in 1, 5, 10 and `top_k`).
    """
    _check_split_access(split_name, allow_test)
    rdir = Path(results_dir) if results_dir else get_paths().ensure().results
    rdir.mkdir(parents=True, exist_ok=True)
    df = load_split(split_name)

    retrieved_doc_lists: list[list[str]] = []
    target_doc_lists: list[list[str]] = df["all_doc_ids"].tolist()
    alias_lists: list[list[str]] = df["alias_doc_ids"].tolist() if "alias_doc_ids" in df.columns else [[] for _ in range(len(df))]
    per_query: list[dict[str, float]] = []
    ks = tuple(sorted({1, 5, 10, top_k}))
    n_docs = max(ks)

    t0 = time.time()
    for _, row in tqdm(df.iterrows(), total=len(df), desc=f"Retrieval [{exp_id} | {split_name}]"):
        q = str(row["question"])
        a = str(row.get("answer", ""))
        targets = row["all_doc_ids"]
        aliases = row["alias_doc_ids"] if "alias_doc_ids" in df.columns else []
        qa_text = f"{q}\n{a}"
        chunks = retrieve_top_documents(retrieve_fn, q, n_docs, targets, qa_text, aliases)
        retrieved_doc_lists.append([k for k, _ in ranked_document_keys(chunks, targets, qa_text, aliases)][:n_docs])
        per_query.append(score_retrieval_chunks_single(chunks, targets, qa_text=qa_text, alias_ids=aliases, ks=ks))
    elapsed = time.time() - t0

    labeled_rows = [row for row, t in zip(per_query, target_doc_lists) if any(t)]
    if not labeled_rows:
        summary = {k: 0.0 for k in (per_query[0].keys() if per_query else [])}
    else:
        keys = list(labeled_rows[0].keys())
        summary = {k: float(sum(r[k] for r in labeled_rows) / len(labeled_rows)) for k in keys}
    summary["n_queries"] = len(target_doc_lists)
    summary["k_unit"] = "unique_documents"
    summary["n_labeled"] = len(labeled_rows)
    summary["experiment_id"] = exp_id
    summary["split"] = split_name
    summary["elapsed_sec"] = round(elapsed, 2)
    summary["git_commit"] = _git_commit()
    summary["timestamp_utc"] = datetime.now(timezone.utc).isoformat()

    out_df = df[["qid", "question"]].copy()
    out_df["target_doc_ids"] = ["|".join(t) for t in target_doc_lists]
    out_df["retrieved_doc_ids"] = ["|".join(r) for r in retrieved_doc_lists]
    for k in per_query[0].keys() if per_query else ():
        out_df[k] = [row[k] for row in per_query]

    csv_path = rdir / f"{exp_id}_{split_name}_retrieval.csv"
    json_path = rdir / f"{exp_id}_{split_name}_retrieval_summary.json"
    _atomic_write_csv(out_df, csv_path)
    payload = {"summary": summary, "config": config_dict or {}, "provenance": provenance or {}}
    _atomic_write_text(json_path, json.dumps(payload, ensure_ascii=False, indent=2))
    return summary


def evaluate_e2e(
    exp_id: str,
    split_name: str,
    retrieve_fn: Callable[[str, int], list[tuple[Chunk, float]]],
    generate_fn: Callable[[str, list[Chunk]], str],
    top_k: int = 5,
    results_dir: str | Path | None = None,
    config_dict: dict | None = None,
    metric_embedder: MetricEmbedder | None = None,
    allow_test: bool = False,
    provenance: dict | None = None,
) -> dict:
    """Run End-to-End RAG evaluation with per-question checkpointing & fixed Cosine metric embedder.

    The checkpoint is tied to a hash of `config_dict`, `top_k` and `provenance` stored next to it;
    resuming with anything different raises instead of mixing predictions from two setups.
    Before each generation the RNGs are seeded with `seed + qid`, so a sampled answer depends only
    on its question and not on whether the run was resumed.
    """
    _check_split_access(split_name, allow_test)
    base_seed = int((config_dict or {}).get("seed", 42))
    seed_everything(base_seed)
    rdir = Path(results_dir) if results_dir else get_paths().ensure().results
    rdir.mkdir(parents=True, exist_ok=True)
    df = load_split(split_name)

    pred_csv = rdir / f"{exp_id}_{split_name}_predictions.csv"
    meta_path = pred_csv.with_name(pred_csv.name + ".meta.json")
    cfg_hash = _config_hash(config_dict, top_k, provenance)
    ctx_ks = tuple(sorted({1, top_k}))
    done_map: dict[int, dict] = {}
    if pred_csv.exists():
        if not meta_path.exists():
            raise RuntimeError(
                f"Checkpoint {pred_csv} has no {meta_path.name}, so it predates config tracking and its "
                "provenance cannot be checked. Delete it (and its .meta.json, if any) and re-run."
            )
        saved_hash = json.loads(meta_path.read_text(encoding="utf-8")).get("config_hash")
        if saved_hash != cfg_hash:
            raise RuntimeError(
                f"Checkpoint {pred_csv} was written with a different config or index (hash {saved_hash} != {cfg_hash}). "
                "Delete it or change experiment_id before re-running."
            )
        existing = pd.read_csv(pred_csv, keep_default_na=False)
        for _, r in existing.iterrows():
            raw_chunks = str(r.get("retrieved_chunks_json", "")).strip()
            try:
                parsed_chunks = [Chunk(**c) for c in json.loads(raw_chunks)]
            except (ValueError, TypeError):
                continue  # unreadable row: regenerate this question
            done_map[int(r["qid"])] = {
                "prediction": str(r["prediction"]),
                "retrieved_chunks_json": raw_chunks,
                "chunks": parsed_chunks,
            }
    else:
        _atomic_write_text(
            meta_path,
            json.dumps(
                {"config_hash": cfg_hash, "config": config_dict or {}, "provenance": provenance or {}, "git_commit": _git_commit()},
                ensure_ascii=False,
                indent=2,
            ),
        )

    def _checkpoint() -> None:
        _atomic_write_csv(
            pd.DataFrame(
                [
                    {
                        "qid": k,
                        "prediction": v["prediction"],
                        "retrieved_doc_ids": "|".join(c.doc_id for c in v["chunks"]),
                        "retrieved_chunks_json": v["retrieved_chunks_json"],
                    }
                    for k, v in sorted(done_map.items())
                ]
            ),
            pred_csv,
        )

    rows_cache: list[dict] = []
    t0 = time.time()
    for _, row in tqdm(df.iterrows(), total=len(df), desc=f"E2E [{exp_id} | {split_name}]"):
        qid = int(row["qid"])
        q = str(row["question"])
        gt = str(row["answer"])
        targets = row["all_doc_ids"]
        aliases = row["alias_doc_ids"] if "alias_doc_ids" in df.columns else []

        cached = done_map.get(qid)
        if cached is not None:
            pred = cached["prediction"]
            chunks = cached["chunks"]
        else:
            chunks = [c for c, _ in retrieve_fn(q, top_k)]
            seed_everything(base_seed + qid)
            pred = generate_fn(q, chunks)
            done_map[qid] = {"prediction": pred, "retrieved_chunks_json": _chunks_to_json(chunks), "chunks": chunks}
            _checkpoint()  # incremental checkpoint after every newly generated answer

        ret_scores = score_retrieval_chunks_single(chunks, targets, qa_text=f"{q}\n{gt}", alias_ids=aliases, ks=ctx_ks)
        rows_cache.append(
            {
                "qid": qid,
                "question": q,
                "ground_truth": gt,
                "prediction": pred,
                "target_doc_ids": "|".join(targets),
                "retrieved_doc_ids": "|".join(k for k, _ in ranked_document_keys(chunks, targets, f"{q}\n{gt}", aliases)),
                **{f"ctx_Hit@{k}": ret_scores[f"Hit@{k}"] for k in ctx_ks},
                f"ctx_MRR@{top_k}": ret_scores[f"MRR@{top_k}"],
            }
        )
    elapsed = time.time() - t0

    embedder = metric_embedder if metric_embedder is not None else MetricEmbedder(METRIC_EMBEDDING_MODEL)
    preds = [r["prediction"] for r in rows_cache]
    trues = [r["ground_truth"] for r in rows_cache]
    gen_scores = score_all(preds, trues, embedder=embedder)

    for r, gs in zip(rows_cache, gen_scores):
        r.update(gs)

    full_df = pd.DataFrame(rows_cache)
    metrics_csv = rdir / f"{exp_id}_{split_name}_metrics.csv"
    _atomic_write_csv(full_df, metrics_csv)

    # Retrieval columns are averaged over labeled questions only, as in `evaluate_retrieval`.
    labeled_mask = [any(t) for t in df["all_doc_ids"].tolist()]
    labeled_df = full_df[labeled_mask]
    summary = {m: float(full_df[m].mean()) for m in METRIC_NAMES}
    for col in [c for c in full_df.columns if c.startswith("ctx_")]:
        summary[col] = float(labeled_df[col].mean()) if len(labeled_df) else 0.0
    summary["ctx_unit"] = f"documents of the top-{top_k} chunks given to the LLM"
    summary["n_labeled"] = int(sum(labeled_mask))
    summary["avg_pred_words"] = float(full_df["prediction"].map(lambda s: len(str(s).split())).mean())
    summary["experiment_id"] = exp_id
    summary["split"] = split_name
    summary["n_questions"] = len(full_df)
    summary["metric_embedding_model"] = METRIC_EMBEDDING_MODEL
    summary["elapsed_sec"] = round(elapsed, 2)
    summary["git_commit"] = _git_commit()
    summary["timestamp_utc"] = datetime.now(timezone.utc).isoformat()

    json_path = rdir / f"{exp_id}_{split_name}_summary.json"
    _atomic_write_text(
        json_path,
        json.dumps({"summary": summary, "config": config_dict or {}, "provenance": provenance or {}}, ensure_ascii=False, indent=2),
    )
    return summary
