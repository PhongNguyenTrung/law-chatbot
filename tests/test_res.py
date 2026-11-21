"""Tests for RES loading and dev/test splitting."""

from lawrag.data.res import load_res, make_splits


def test_load_res_shape():
    df = load_res()
    assert len(df) >= 2700
    assert {"qid", "question", "answer", "doc_ids"} <= set(df.columns)
    assert df["question"].str.len().min() > 0


def test_splits_are_disjoint_and_deterministic():
    df = load_res()
    a, b = make_splits(df), make_splits(df)
    assert len(a["dev"]) == 100 and len(a["test"]) == 200
    assert set(a["dev"].qid).isdisjoint(a["test"].qid)
    assert list(a["test"].qid) == list(b["test"].qid)
