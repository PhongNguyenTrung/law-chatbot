"""Load the RES question-answer dataset and build fixed dev/test splits."""

from __future__ import annotations

import hashlib
import json
import re
import warnings
from pathlib import Path

import pandas as pd

from lawrag.config import PROJECT_ROOT, SEED, get_paths
from lawrag.data.corpus import build_corpus_docs_by_id
from lawrag.data.labels import (
    drop_truncated_ids,
    extract_citations_with_aliases,
    law_number_names,
    match_citation,
    normalize_doc_id,
    repair_truncated_ids,
    resolve_alias,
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
    qa_texts = [f"{q}\n{a}" for q, a in zip(df["question"], df["answer"])]
    extracted = [extract_citations_with_aliases(t) for t in qa_texts]
    text_cites = [cites for cites, _ in extracted]
    # A law cited by number somewhere ("Luật X số 47/2010/QH12") gets the same ID as its name.
    number_to_name = law_number_names(qa_texts)

    def _canon(ids: list[str]) -> list[str]:
        return drop_truncated_ids(list(dict.fromkeys(number_to_name.get(i, i) for i in ids)))

    # Excel IDs, normalised. Truncated ones (`11/2023/QĐ-TT`, `72/2025/QH`) are repaired from the
    # full form in the same question/answer, else from a unique full form anywhere in RES.
    all_cites = sorted({c for cites in text_cites for c in cites})
    df["doc_ids"] = [
        _canon(repair_truncated_ids(repair_truncated_ids([normalize_doc_id(d) for d in ids], cites), all_cites))
        for ids, cites in zip(raw_excel, text_cites)
    ]
    df["all_doc_ids"] = [_canon(ids + cites) for ids, cites in zip(df["doc_ids"], text_cites)]
    # IDs produced by resolving a law title through NAMED_LAW_ALIASES (Excel or text): only these
    # may skip the issue-year check in `match_citation`.
    df["alias_doc_ids"] = [
        sorted(aliased | {a for a in map(resolve_alias, raw) if a})
        for (_, aliased), raw in zip(extracted, raw_excel)
    ]
    try:
        docs_by_id = build_corpus_docs_by_id(get_paths().corpus_dir)
    except FileNotFoundError:
        df["in_corpus"] = False
    else:
        df["in_corpus"] = [
            bool(verified_doc_ids(ids, f"{q}\n{a}", docs_by_id, aliased))
            for ids, q, a, aliased in zip(df["all_doc_ids"], df["question"], df["answer"], df["alias_doc_ids"])
        ]
    df.insert(0, "qid", range(len(df)))
    return df


def verified_doc_ids(ids: list[str], qa_text: str, docs_by_id: dict, alias_ids) -> set[str]:
    """IDs of `ids` whose cited document is verifiably in the corpus (see `match_citation`)."""
    alias_ids = set(alias_ids)
    return {i for i in ids if match_citation(i, qa_text, docs_by_id, from_alias=i in alias_ids)}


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
            alias_doc_ids=part["alias_doc_ids"].map("|".join),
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


# Current frozen evaluation set. eval_v1 (configs/eval_v1.json) was superseded before any system
# was run, because some truncated labels were not repaired; it is kept for the record.
EVAL_VERSION = "eval_v2"
EVAL_MANIFEST = PROJECT_ROOT / "configs" / f"{EVAL_VERSION}.json"
_LABEL_COLUMNS = ("qid", "doc_ids", "all_doc_ids", "alias_doc_ids")


def _sha256(obj) -> str:
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def eval_fingerprint(df: pd.DataFrame, splits: dict[str, pd.DataFrame]) -> dict:
    """Fingerprint of the evaluation labels and split membership (see configs/<EVAL_VERSION>.json).

    `labels_sha256` covers the cleaned citation labels of all RES rows; `splits` lists the qids
    of every split. Any change to label cleaning or splitting changes this fingerprint.
    """
    labels = [[row[c] if c == "qid" else list(row[c]) for c in _LABEL_COLUMNS] for _, row in df.iterrows()]
    return {
        "n_questions": len(df),
        "labels_sha256": _sha256([[int(r[0]), *r[1:]] for r in labels]),
        "splits": {name: sorted(int(q) for q in part["qid"]) for name, part in sorted(splits.items())},
    }


def load_split(name: str, data_dir: str | Path | None = None) -> pd.DataFrame:
    p = Path(data_dir or get_paths().processed) / f"res_{name}.csv"
    df = pd.read_csv(p)
    for col in ("doc_ids", "all_doc_ids", "alias_doc_ids"):
        if col in df.columns:
            df[col] = df[col].fillna("").map(lambda s: [x for x in str(s).split("|") if x])
    return df
