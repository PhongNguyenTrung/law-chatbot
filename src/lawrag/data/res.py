"""Load the RES question-answer dataset and build fixed dev/test splits."""

from __future__ import annotations

import re
import warnings
from pathlib import Path

import pandas as pd

from lawrag.config import SEED, get_paths
from lawrag.data.corpus import (
    build_corpus_docs_by_id,
    drop_truncated_ids,
    extract_citations_from_text,
    match_citation,
    normalize_doc_id,
    repair_truncated_ids,
)

# Original column names in RES.xlsx (sheet "Câu hỏi và câu trả lời")
COL_QUESTION = "Câu Hỏi"
COL_ANSWER = "Trả lời"
COL_DOC_IDS = "Số hiệu VBPL (Trích xuất)"

RENAME = {COL_QUESTION: "question", COL_ANSWER: "answer", COL_DOC_IDS: "doc_ids"}


def load_res(path: str | Path | None = None) -> pd.DataFrame:
    """Return a clean DataFrame: qid, question, answer, doc_ids (normalised Excel IDs), all_doc_ids, in_corpus."""
    path = Path(path) if path else get_paths().res_xlsx
    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
    else:
        df = pd.read_excel(path, sheet_name=0)
    df = df[list(RENAME)].rename(columns=RENAME)
    df = df.dropna(subset=["question", "answer"]).reset_index(drop=True)
    df["question"] = df["question"].astype(str).str.strip()
    df["answer"] = df["answer"].astype(str).str.strip()
    raw_excel = df["doc_ids"].fillna("").astype(str).map(_split_doc_ids)
    text_cites = [extract_citations_from_text(f"{q}\n{a}") for q, a in zip(df["question"], df["answer"])]
    # Excel IDs, normalised; truncated ones (`11/2023/QĐ-TT`, `03/2025/TT`) repaired from the text.
    df["doc_ids"] = [
        drop_truncated_ids(repair_truncated_ids([normalize_doc_id(d) for d in ids], cites))
        for ids, cites in zip(raw_excel, text_cites)
    ]
    df["all_doc_ids"] = [
        drop_truncated_ids(list(dict.fromkeys(ids + cites))) for ids, cites in zip(df["doc_ids"], text_cites)
    ]
    try:
        docs_by_id = build_corpus_docs_by_id(get_paths().corpus_dir)
    except FileNotFoundError:
        df["in_corpus"] = False
    else:
        df["in_corpus"] = [
            any(match_citation(i, f"{q}\n{a}", docs_by_id) for i in ids)
            for ids, q, a in zip(df["all_doc_ids"], df["question"], df["answer"])
        ]
    df.insert(0, "qid", range(len(df)))
    return df


NO_DOC_ID = "Không trích xuất được"  # placeholder in RES when no reference could be extracted


def _split_doc_ids(s: str) -> list[str]:
    return [p.strip() for p in re.split(r"[;\n]+", s) if p.strip() and p.strip() != NO_DOC_ID]


def make_splits(df: pd.DataFrame, n_dev: int = 100, n_test: int = 200, seed: int = SEED) -> dict[str, pd.DataFrame]:
    """Disjoint random dev/test splits (fixed seed) plus the retrieval benchmark subsets.

    * `covered`      : questions whose cited document is verifiably in the corpus, EXCLUDING every
                       `test` question -> safe to use for retrieval tuning.
    * `covered_test` : the covered questions that belong to `test` -> frozen, final report only.
    """
    shuffled = df.sample(frac=1.0, random_state=seed)
    dev = shuffled.iloc[:n_dev].sort_values("qid")
    test = shuffled.iloc[n_dev : n_dev + n_test].sort_values("qid")
    splits = {"dev": dev.reset_index(drop=True), "test": test.reset_index(drop=True)}
    if "in_corpus" in df.columns and df["in_corpus"].any():
        covered = df[df["in_corpus"]]
        in_test = covered["qid"].isin(test["qid"])
        splits["covered"] = covered[~in_test].sort_values("qid").reset_index(drop=True)
        splits["covered_test"] = covered[in_test].sort_values("qid").reset_index(drop=True)
    return splits


COVERED_SPLITS = ("covered", "covered_test")


def save_splits(out_dir: str | Path | None = None, **kwargs) -> dict[str, Path]:
    out_dir = Path(out_dir) if out_dir else get_paths().ensure().processed
    splits = make_splits(load_res(), **kwargs)
    written = {}
    for name, part in splits.items():
        p = Path(out_dir) / f"res_{name}.csv"
        part.assign(
            doc_ids=part["doc_ids"].map("|".join),
            all_doc_ids=part["all_doc_ids"].map("|".join),
        ).to_csv(p, index=False)
        written[name] = p
    if not any(name in splits for name in COVERED_SPLITS):
        stale = [Path(out_dir) / f"res_{n}.csv" for n in COVERED_SPLITS if (Path(out_dir) / f"res_{n}.csv").exists()]
        for p in stale:
            p.unlink()
        warnings.warn(
            "Corpus not found (or no RES question matches it): `covered` splits were not written"
            + (f"; removed stale {[p.name for p in stale]}" if stale else "")
            + ". Unzip Dataset.zip into data/raw/ (or set LAWRAG_CORPUS) and rerun scripts/make_splits.py.",
            stacklevel=2,
        )
    return written


def load_split(name: str, data_dir: str | Path | None = None) -> pd.DataFrame:
    p = Path(data_dir or get_paths().processed) / f"res_{name}.csv"
    df = pd.read_csv(p)
    for col in ("doc_ids", "all_doc_ids"):
        if col in df.columns:
            df[col] = df[col].fillna("").map(lambda s: [x for x in str(s).split("|") if x])
    return df
