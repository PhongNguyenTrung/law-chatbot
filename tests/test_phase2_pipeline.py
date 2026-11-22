"""Tests for Phase 2 modules: retrieval metrics, baseline chunker, prompt builder, and evaluation runner."""

from pathlib import Path

import pytest

from lawrag.chunking.fixed_size import (
    Chunk,
    normalize_baseline_doc,
    split_text_recursive_char,
)
from lawrag.eval.metrics import MetricEmbedder
from lawrag.eval.retrieval_metrics import (
    score_retrieval_batch,
    score_retrieval_chunks_single,
    score_retrieval_single,
    unique_ranked_doc_ids,
)
from lawrag.eval.runner import evaluate_e2e, evaluate_retrieval
from lawrag.generation.prompts import format_baseline_prompt, format_legal_prompt
from lawrag.index.dense_faiss import index_dir_for_config


def test_unique_ranked_doc_ids_deduplicates_preserving_rank():
    raw = ["14/2022/tt-nhnn", "14/2022/TT-NHNN", "6150/TB-BLĐTBXH", "Bộ luật Lao động 2019"]
    assert unique_ranked_doc_ids(raw) == ["14/2022/TT-NHNN", "6150/TB-BLĐTBXH", "45/2019/QH14"]


def test_score_retrieval_single_and_batch():
    s = score_retrieval_single(
        retrieved_doc_ids=["01/QĐ-UBND", "14/2022/TT-NHNN", "14/2022/TT-NHNN", "6150/TB-BLĐTBXH"],
        target_doc_ids=["14/2022/TT-NHNN"],
        ks=(1, 5),
    )
    assert s["Hit@1"] == 0.0
    assert s["Hit@5"] == 1.0
    assert s["MRR@5"] == pytest.approx(0.5)

    _, summary = score_retrieval_batch(
        [["01/QĐ-UBND", "14/2022/TT-NHNN"], ["6150/TB-BLĐTBXH"]],
        [["14/2022/TT-NHNN"], ["6150/TB-BLĐTBXH"]],
        ks=(1, 5),
    )
    assert summary["Hit@1"] == pytest.approx(0.5)
    assert summary["Hit@5"] == pytest.approx(1.0)
    assert summary["MRR@5"] == pytest.approx(0.75)


def test_baseline_chunker_respects_size_and_overlap():
    text = " ".join(f"điều_{i}" for i in range(600))
    norm = normalize_baseline_doc(text, lowercase=True, strip_newlines=True)
    pieces = split_text_recursive_char(norm, chunk_size=500, chunk_overlap=50)
    assert len(pieces) >= 8
    assert all(len(p) <= 500 for p in pieces)


def test_prompt_templates():
    chunks = [Chunk(chunk_id=0, doc_id="50/2024/TT-NHNN", filename="50_2024_TT-NHNN.txt", text="Nội dung điều 17", section="Điều 17")]
    p_base = format_baseline_prompt("Câu hỏi thử?", chunks)
    assert "Trả lời ngắn gọn và chính xác nhất có thể:" in p_base
    assert "Nội dung điều 17" in p_base

    msgs = format_legal_prompt("Câu hỏi thử?", chunks)
    assert len(msgs) == 2
    assert "50/2024/TT-NHNN" in msgs[1]["content"]


class _DummyEmbedder(MetricEmbedder):
    def encode(self, texts: list[str]):
        import numpy as np

        return np.ones((len(texts), 8), dtype=np.float32)


def test_runner_checkpoint_and_resume(tmp_path: Path, monkeypatch):
    import pandas as pd
    import lawrag.eval.runner as runner_mod

    fake_df = pd.DataFrame(
        {
            "qid": [1, 2],
            "question": ["Hỏi 1?", "Hỏi 2?"],
            "answer": ["Căn cứ Điều 1 quy định A", "Căn cứ Điều 2 quy định B"],
            "doc_ids": [["14/2022/TT-NHNN"], ["6150/TB-BLĐTBXH"]],
            "all_doc_ids": [["14/2022/TT-NHNN"], ["6150/TB-BLĐTBXH"]],
        }
    )
    monkeypatch.setattr(runner_mod, "load_split", lambda _name: fake_df)

    dummy_chunk = Chunk(chunk_id=0, doc_id="14/2022/TT-NHNN", filename="14_2022_TT-NHNN.txt", text="Điều 1")
    calls = {"gen": 0}

    def fake_retrieve(_q: str, _k: int):
        return [(dummy_chunk, 0.1)]

    def fake_generate(q: str, _chunks: list[Chunk]) -> str:
        calls["gen"] += 1
        return f"Căn cứ Điều 1 trả lời cho {q}"

    ret_sum = evaluate_retrieval("TEST_EXP", "dev", fake_retrieve, top_k=5, results_dir=tmp_path)
    assert ret_sum["Hit@1"] == pytest.approx(0.5)

    e2e_sum1 = evaluate_e2e(
        "TEST_EXP",
        "dev",
        fake_retrieve,
        fake_generate,
        top_k=5,
        results_dir=tmp_path,
        metric_embedder=_DummyEmbedder("dummy"),
    )
    assert calls["gen"] == 2
    assert e2e_sum1["Cosine_Similarity"] == pytest.approx(1.0)

    # Re-running must resume from checkpoint without calling fake_generate again
    e2e_sum2 = evaluate_e2e(
        "TEST_EXP",
        "dev",
        fake_retrieve,
        fake_generate,
        top_k=5,
        results_dir=tmp_path,
        metric_embedder=_DummyEmbedder("dummy"),
    )
    assert calls["gen"] == 2
    assert e2e_sum2["ROUGE_L"] == pytest.approx(e2e_sum1["ROUGE_L"])


def test_score_retrieval_chunks_rejects_same_number_wrong_year_or_province():
    # 145/QĐ-TTG in corpus is from 2016, but QA text asks about 145/QĐ-TTg năm 2024 -> must NOT count as a hit
    wrong_year_chunk = Chunk(
        chunk_id=0, doc_id="145/QĐ-TTG", filename="145_QĐ-TTg.txt", text="Nội dung 2016", year=2016
    )
    scores = score_retrieval_chunks_single(
        [wrong_year_chunk],
        target_doc_ids=["145/QĐ-TTG"],
        qa_text="Theo Quyết định 145/QĐ-TTg năm 2024 quy định",
        ks=(1, 5),
    )
    assert scores["Hit@1"] == 0.0 and scores["Hit@5"] == 0.0

    # Correct year -> counts as a hit
    right_year_chunk = Chunk(
        chunk_id=1, doc_id="145/QĐ-TTG", filename="145_QĐ-TTg.txt", text="Nội dung 2024", year=2024
    )
    scores_ok = score_retrieval_chunks_single(
        [wrong_year_chunk, right_year_chunk],
        target_doc_ids=["145/QĐ-TTG"],
        qa_text="Theo Quyết định 145/QĐ-TTg năm 2024 quy định",
        ks=(1, 5),
    )
    assert scores_ok["Hit@1"] == 0.0
    assert scores_ok["Hit@5"] == 1.0
    assert scores_ok["MRR@5"] == pytest.approx(0.5)

    # Match via header_id when filename doc_id differs
    hdr_chunk = Chunk(
        chunk_id=2, doc_id="14_VBHN-VPQH_1", header_id="14/VBHN-VPQH", filename="14_VBHN-VPQH_1.txt", text="Nội dung", year=2024
    )
    scores_hdr = score_retrieval_chunks_single(
        [hdr_chunk],
        target_doc_ids=["14/VBHN-VPQH"],
        qa_text="Văn bản hợp nhất 14/VBHN-VPQH năm 2024",
        ks=(1, 5),
    )
    assert scores_hdr["Hit@1"] == 1.0


def test_runner_refuses_frozen_test_splits_without_allow_test(tmp_path: Path):
    dummy_chunk = Chunk(chunk_id=0, doc_id="14/2022/TT-NHNN", filename="14_2022_TT-NHNN.txt", text="Điều 1")
    for split in ("test", "covered_test"):
        with pytest.raises(PermissionError):
            evaluate_retrieval("TEST_EXP", split, lambda _q, _k: [(dummy_chunk, 0.1)], results_dir=tmp_path)
        with pytest.raises(PermissionError):
            evaluate_e2e(
                "TEST_EXP",
                split,
                lambda _q, _k: [(dummy_chunk, 0.1)],
                lambda _q, _c: "ans",
                results_dir=tmp_path,
                metric_embedder=_DummyEmbedder("dummy"),
            )


def test_index_dir_for_config_includes_all_chunk_and_metric_flags(tmp_path: Path):
    cfg1 = {
        "chunking": {"method": "fixed_char", "chunk_size": 2000, "chunk_overlap": 50, "lowercase": True, "strip_newlines": True},
        "retrieval": {"embedding_model": "keepitreal/vietnamese-sbert", "metric": "l2", "normalize_embeddings": False},
    }
    cfg2 = {
        "chunking": {"method": "fixed_char", "chunk_size": 2000, "chunk_overlap": 50, "lowercase": True, "strip_newlines": False},
        "retrieval": {"embedding_model": "keepitreal/vietnamese-sbert", "metric": "ip", "normalize_embeddings": True},
    }
    assert index_dir_for_config(cfg1, tmp_path) != index_dir_for_config(cfg2, tmp_path)
