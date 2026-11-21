"""Unit tests: ported metrics must behave exactly like the baseline notebook."""

import math

import pytest

from lawrag.eval.metrics import (
    bleu_score_simple,
    cosine_from_vectors,
    jaccard_similarity,
    normalize_text,
    rouge_l_score,
    score_all,
    token_overlap_score,
)


def test_normalize_text():
    assert normalize_text("Căn cứ  Điều 5,\nKhoản 2!") == "căn cứ điều 5 khoản 2"


def test_identical_strings_score_one():
    s = "Căn cứ khoản 2 Điều 17 Thông tư 50/2024/TT-NHNN"
    assert jaccard_similarity(s, s) == 1.0
    assert token_overlap_score(s, s) == 1.0
    assert bleu_score_simple(s, s) == 1.0
    assert rouge_l_score(s, s) == 1.0


def test_empty_inputs():
    assert jaccard_similarity("", "a") == 0.0
    assert token_overlap_score("a", "") == 0.0
    assert bleu_score_simple("", "a") == 0.0
    assert rouge_l_score("a", "") == 0.0


def test_known_values():
    pred, true = "a b c", "a b d e"
    assert jaccard_similarity(pred, true) == pytest.approx(2 / 5)
    assert token_overlap_score(pred, true) == pytest.approx(2 / 4)
    # precision 2/3, brevity penalty exp(1 - 4/3)
    assert bleu_score_simple(pred, true) == pytest.approx(2 / 3 * math.exp(1 - 4 / 3))
    # LCS = 2 -> P = 2/3, R = 1/2
    assert rouge_l_score(pred, true) == pytest.approx(2 * (2 / 3) * 0.5 / (2 / 3 + 0.5))


def test_short_answers_are_penalised():
    true = " ".join(f"w{i}" for i in range(300))
    short = " ".join(f"w{i}" for i in range(30))
    assert bleu_score_simple(short, true) < 0.01


def test_cosine_and_score_all_without_embedder():
    assert cosine_from_vectors([1, 0], [1, 0]) == pytest.approx(1.0)
    assert cosine_from_vectors([1, 0], [0, 1]) == pytest.approx(0.0)
    rows = score_all(["a b"], ["a b"])
    assert rows[0]["Cosine_Similarity"] == 0.0 and rows[0]["ROUGE_L"] == 1.0
