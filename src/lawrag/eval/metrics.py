"""Answer-quality metrics, ported VERBATIM from RAG-assignment/Baseline.ipynb.

Do not change the formulas: all experiments must be scored exactly like the
baseline. The only addition is `score_all` / `MetricEmbedder`, which batch the
cosine computation with a fixed embedding model (see config.METRIC_EMBEDDING_MODEL).
"""

from __future__ import annotations

import re
from collections import Counter

import numpy as np

METRIC_NAMES = ["Cosine_Similarity", "Jaccard_Similarity", "Token_Overlap", "BLEU_Score", "ROUGE_L"]


def normalize_text(text: str) -> str:
    text = str(text).lower().replace("\n", " ").strip()
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text


def jaccard_similarity(pred: str, true: str) -> float:
    pred_words = set(normalize_text(pred).split())
    true_words = set(normalize_text(true).split())
    return len(pred_words & true_words) / len(pred_words | true_words) if pred_words and true_words else 0.0


def token_overlap_score(pred: str, true: str) -> float:
    pred_words = normalize_text(pred).split()
    true_words = normalize_text(true).split()
    if not true_words:
        return 0.0
    return sum((Counter(pred_words) & Counter(true_words)).values()) / len(true_words)


def bleu_score_simple(pred: str, true: str) -> float:
    pred_words = normalize_text(pred).split()
    true_words = normalize_text(true).split()
    if not pred_words or not true_words:
        return 0.0
    overlap = sum((Counter(pred_words) & Counter(true_words)).values())
    precision = overlap / len(pred_words)
    bp = 1.0 if len(pred_words) >= len(true_words) else np.exp(1 - len(true_words) / len(pred_words))
    return float(bp * precision)


def rouge_l_score(pred: str, true: str) -> float:
    pred_words = normalize_text(pred).split()
    true_words = normalize_text(true).split()
    if not pred_words or not true_words:
        return 0.0
    m, n = len(pred_words), len(true_words)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if pred_words[i - 1] == true_words[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
    lcs = dp[m][n]
    precision = lcs / m
    recall = lcs / n
    return 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0


def cosine_from_vectors(pred_vec, true_vec) -> float:
    a, b = np.asarray(pred_vec, dtype=np.float64), np.asarray(true_vec, dtype=np.float64)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / denom) if denom else 0.0


class MetricEmbedder:
    """Fixed embedding model for the Cosine metric (lazy-loaded sentence-transformers).

    Equivalent to the baseline's `HuggingFaceEmbeddings(...).embed_query`.
    """

    def __init__(self, model_name: str | None = None, device: str | None = None):
        from lawrag.config import METRIC_EMBEDDING_MODEL

        self.model_name = model_name or METRIC_EMBEDDING_MODEL
        self.device = device
        self._model = None

    def encode(self, texts: list[str]) -> np.ndarray:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name, device=self.device)
        return self._model.encode(texts, batch_size=64, show_progress_bar=False)


def score_all(preds: list[str], trues: list[str], embedder: MetricEmbedder | None = None) -> list[dict]:
    """Compute the 5 baseline metrics for each (pred, true) pair."""
    assert len(preds) == len(trues)
    cos = [0.0] * len(preds)
    if embedder is not None:
        idx = [i for i, (p, t) in enumerate(zip(preds, trues)) if p and t]
        if idx:
            pv = embedder.encode([preds[i] for i in idx])
            tv = embedder.encode([trues[i] for i in idx])
            for k, i in enumerate(idx):
                cos[i] = cosine_from_vectors(pv[k], tv[k])
    return [
        {
            "Cosine_Similarity": cos[i],
            "Jaccard_Similarity": jaccard_similarity(p, t),
            "Token_Overlap": token_overlap_score(p, t),
            "BLEU_Score": bleu_score_simple(p, t),
            "ROUGE_L": rouge_l_score(p, t),
        }
        for i, (p, t) in enumerate(zip(preds, trues))
    ]
