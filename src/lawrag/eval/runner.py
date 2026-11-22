"""Experiment evaluation runner with per-question checkpointing and metadata logging.

Supports:
1. Retrieval-only evaluation (`mode="retrieval"`): fast, no LLM required, scores
   `Hit@1, Hit@5, Hit@10, MRR@10` on `covered` (69 tuning questions) or `dev` (100 questions).
2. Full End-to-End RAG evaluation (`mode="e2e"`): runs retrieval + LLM generation,
   checkpoints each row to `<results_dir>/<exp_id>_<split>_predictions.csv` so an
   interrupted Colab session resumes seamlessly, and computes the 5 Baseline metrics
   using the fixed `keepitreal/vietnamese-sbert` metric embedder.
"""

from __future__ import annotations

import json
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
    score_retrieval_batch,
    score_retrieval_chunks_single,
    score_retrieval_single,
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
) -> dict:
    """Run retrieval evaluation on `split_name` ('covered', 'dev', 'test', or 'covered_test') and save CSV + summary JSON."""
    _check_split_access(split_name, allow_test)
    rdir = Path(results_dir) if results_dir else get_paths().ensure().results
    rdir.mkdir(parents=True, exist_ok=True)
    df = load_split(split_name)

    retrieved_doc_lists: list[list[str]] = []
    target_doc_lists: list[list[str]] = df["all_doc_ids"].tolist()
    alias_lists: list[list[str]] = df["alias_doc_ids"].tolist() if "alias_doc_ids" in df.columns else [[] for _ in range(len(df))]
    per_query: list[dict[str, float]] = []

    t0 = time.time()
    for _, row in tqdm(df.iterrows(), total=len(df), desc=f"Retrieval [{exp_id} | {split_name}]"):
        q = str(row["question"])
        a = str(row.get("answer", ""))
        targets = row["all_doc_ids"]
        aliases = row["alias_doc_ids"] if "alias_doc_ids" in df.columns else []
        hits = retrieve_fn(q, top_k)
        chunks = [c for c, _ in hits]
        retrieved_doc_lists.append([c.doc_id for c in chunks])
        per_query.append(
            score_retrieval_chunks_single(
                chunks,
                targets,
                qa_text=f"{q}\n{a}",
                alias_ids=aliases,
                ks=(1, 5, 10),
            )
        )
    elapsed = time.time() - t0

    labeled_rows = [row for row, t in zip(per_query, target_doc_lists) if any(t)]
    if not labeled_rows:
        summary = {k: 0.0 for k in (per_query[0].keys() if per_query else [])}
    else:
        keys = list(labeled_rows[0].keys())
        summary = {k: float(sum(r[k] for r in labeled_rows) / len(labeled_rows)) for k in keys}
    summary["n_queries"] = len(target_doc_lists)
    summary["n_labeled"] = len(labeled_rows)
    summary["experiment_id"] = exp_id
    summary["split"] = split_name
    summary["elapsed_sec"] = round(elapsed, 2)
    summary["git_commit"] = _git_commit()
    summary["timestamp_utc"] = datetime.now(timezone.utc).isoformat()

    out_df = df[["qid", "question"]].copy()
    out_df["target_doc_ids"] = ["|".join(t) for t in target_doc_lists]
    out_df["retrieved_doc_ids"] = ["|".join(r[:10]) for r in retrieved_doc_lists]
    for k in ("Hit@1", "Hit@5", "Hit@10", "MRR@10", "Recall@5"):
        out_df[k] = [row[k] for row in per_query]

    csv_path = rdir / f"{exp_id}_{split_name}_retrieval.csv"
    json_path = rdir / f"{exp_id}_{split_name}_retrieval_summary.json"
    out_df.to_csv(csv_path, index=False)
    payload = {"summary": summary, "config": config_dict or {}}
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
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
) -> dict:
    """Run End-to-End RAG evaluation with per-question checkpointing & fixed Cosine metric embedder."""
    _check_split_access(split_name, allow_test)
    seed_everything((config_dict or {}).get("seed", 42))
    rdir = Path(results_dir) if results_dir else get_paths().ensure().results
    rdir.mkdir(parents=True, exist_ok=True)
    df = load_split(split_name)

    pred_csv = rdir / f"{exp_id}_{split_name}_predictions.csv"
    done_map: dict[int, dict] = {}
    if pred_csv.exists():
        existing = pd.read_csv(pred_csv)
        for _, r in existing.iterrows():
            raw_chunks = r.get("retrieved_chunks_json", "")
            parsed_chunks: list[Chunk] | None = None
            if not pd.isna(raw_chunks) and str(raw_chunks).strip():
                try:
                    parsed_chunks = [Chunk(**c) for c in json.loads(str(raw_chunks))]
                except Exception:
                    parsed_chunks = None
            done_map[int(r["qid"])] = {
                "prediction": "" if pd.isna(r["prediction"]) else str(r["prediction"]),
                "retrieved_doc_ids": "" if pd.isna(r.get("retrieved_doc_ids", "")) else str(r["retrieved_doc_ids"]),
                "retrieved_chunks_json": "" if pd.isna(raw_chunks) else str(raw_chunks),
                "chunks": parsed_chunks,
            }

    rows_cache: list[dict] = []
    t0 = time.time()
    for _, row in tqdm(df.iterrows(), total=len(df), desc=f"E2E [{exp_id} | {split_name}]"):
        qid = int(row["qid"])
        q = str(row["question"])
        gt = str(row["answer"])
        targets = row["all_doc_ids"]
        aliases = row["alias_doc_ids"] if "alias_doc_ids" in df.columns else []

        if qid in done_map:
            pred = done_map[qid]["prediction"]
            ret_ids = [x for x in done_map[qid]["retrieved_doc_ids"].split("|") if x]
            cached_chunks = done_map[qid].get("chunks")
            if cached_chunks is not None:
                ret_scores = score_retrieval_chunks_single(
                    cached_chunks, targets, qa_text=f"{q}\n{gt}", alias_ids=aliases, ks=(1, 5)
                )
            else:
                ret_scores = score_retrieval_single(ret_ids, targets, ks=(1, 5))
        else:
            hits = retrieve_fn(q, top_k)
            chunks = [c for c, _ in hits]
            ret_ids = [c.doc_id for c in chunks]
            pred = generate_fn(q, chunks)
            chunks_json = json.dumps(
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
            done_map[qid] = {
                "prediction": pred,
                "retrieved_doc_ids": "|".join(ret_ids),
                "retrieved_chunks_json": chunks_json,
                "chunks": chunks,
            }
            # Incremental checkpoint after every newly generated answer
            pd.DataFrame(
                [
                    {
                        "qid": k,
                        "prediction": v["prediction"],
                        "retrieved_doc_ids": v["retrieved_doc_ids"],
                        "retrieved_chunks_json": v.get("retrieved_chunks_json", ""),
                    }
                    for k, v in sorted(done_map.items())
                ]
            ).to_csv(pred_csv, index=False)
            ret_scores = score_retrieval_chunks_single(
                chunks, targets, qa_text=f"{q}\n{gt}", alias_ids=aliases, ks=(1, 5)
            )
        rows_cache.append(
            {
                "qid": qid,
                "question": q,
                "ground_truth": gt,
                "prediction": pred,
                "target_doc_ids": "|".join(targets),
                "retrieved_doc_ids": "|".join(ret_ids),
                "Hit@1": ret_scores["Hit@1"],
                "Hit@5": ret_scores["Hit@5"],
                "MRR@5": ret_scores["MRR@5"],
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
    full_df.to_csv(metrics_csv, index=False)

    labeled_mask = [bool(t) for t in df["all_doc_ids"].tolist()]
    labeled_df = full_df[labeled_mask] if any(labeled_mask) else full_df
    summary = {m: float(full_df[m].mean()) for m in METRIC_NAMES}
    summary["Hit@1"] = float(labeled_df["Hit@1"].mean()) if len(labeled_df) else 0.0
    summary["Hit@5"] = float(labeled_df["Hit@5"].mean()) if len(labeled_df) else 0.0
    summary["MRR@5"] = float(labeled_df["MRR@5"].mean()) if len(labeled_df) else 0.0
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
    json_path.write_text(
        json.dumps({"summary": summary, "config": config_dict or {}}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary
