"""The evaluation labels and splits are frozen in configs/eval_v1.json (AGENTS.md rule 2)."""

import json

import pytest

from lawrag.data.res import EVAL_MANIFEST, eval_fingerprint, load_res, make_splits


@pytest.fixture(scope="module")
def current():
    df = load_res()
    splits = make_splits(df)
    return df, splits, eval_fingerprint(df, splits)


def test_labels_and_dev_test_match_frozen_manifest(current):
    _, _, fp = current
    frozen = json.loads(EVAL_MANIFEST.read_text(encoding="utf-8"))
    assert fp["labels_sha256"] == frozen["labels_sha256"], "RES labels changed after freezing (eval_v1)"
    for name in ("dev", "test"):
        assert fp["splits"][name] == frozen["splits"][name], f"{name} split changed after freezing"


def test_covered_splits_match_frozen_manifest(current):
    _, splits, fp = current
    if "covered" not in splits:
        pytest.skip("corpus not available: covered splits not built")
    frozen = json.loads(EVAL_MANIFEST.read_text(encoding="utf-8"))
    for name in ("covered", "covered_test"):
        assert fp["splits"][name] == frozen["splits"][name], f"{name} split changed after freezing"
