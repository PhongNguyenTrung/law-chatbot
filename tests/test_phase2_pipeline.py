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


# Reference outputs produced by langchain_text_splitters 1.1.3
# RecursiveCharacterTextSplitter(chunk_size=cs, chunk_overlap=co, length_function=len).split_text(text).
# The port also matched LangChain on all 16.440 corpus files (176.506 chunks, as in Baseline.ipynb).
_LANGCHAIN_REFERENCE = [
    (
        "điều 1. phạm vi điều chỉnh thông tư này quy định về hoạt động thanh toán qua tài khoản thanh toán của khách hàng tại ngân hàng",
        40,
        10,
        [
            "điều 1. phạm vi điều chỉnh thông tư này",
            "tư này quy định về hoạt động thanh toán",
            "toán qua tài khoản thanh toán của khách",
            "của khách hàng tại ngân hàng",
        ],
    ),
    (
        "a" * 25 + " bb cc " + "d" * 30 + " e",
        20,
        5,
        ["a" * 20, "a" * 10, "bb cc", "d" * 19, "d" * 16, "e"],
    ),
    (
        "x y z " * 12,
        10,
        3,
        ["x y z x y", "y z x y z", "z x y z x", "x y z x y", "y z x y z", "z x y z x", "x y z x y", "y z x y z", "z x y z"],
    ),
    (
        "đoạn một.\n\nđoạn hai dài hơn một chút.\nmột dòng.\n\nđoạn ba",
        18,
        4,
        ["đoạn một.", "đoạn hai dài hơn", "hơn một chút.", "một dòng.", "đoạn ba"],
    ),
]


@pytest.mark.parametrize("text,chunk_size,chunk_overlap,expected", _LANGCHAIN_REFERENCE)
def test_baseline_chunker_matches_langchain(text, chunk_size, chunk_overlap, expected):
    assert split_text_recursive_char(text, chunk_size=chunk_size, chunk_overlap=chunk_overlap) == expected


def test_normalize_baseline_doc_matches_baseline_notebook():
    raw = "Điều 1.\nPhạm vi  \n"
    # Baseline.ipynb: page_content.replace("\n", " ").lower().strip(); no Unicode normalisation
    assert normalize_baseline_doc(raw) == raw.replace("\n", " ").lower().strip()
    decomposed = "Đièu"  # NFD "Điều" must stay NFD, as in the baseline
    assert normalize_baseline_doc(decomposed) == decomposed.lower()


def test_chunk_without_header_metadata_is_not_a_hit_for_yearless_or_local_ids():
    # match_citation rejects these pairs when building labels, so scoring must reject them too.
    for target, fname in (("1011/QĐ-UBND", "1011_QĐ-UBND.txt"), ("11-TT-LB", "11-TT-LB.txt")):
        chunk = Chunk(chunk_id=0, doc_id=target, filename=fname, text="...", year=None, place=None)
        scores = score_retrieval_chunks_single(
            [chunk], [target], qa_text=f"Theo văn bản {target} năm 2024 của tỉnh Bình Dương", ks=(1,)
        )
        assert scores["Hit@1"] == 0.0


def test_retrieval_hit_at_k_counts_unique_documents(tmp_path: Path, monkeypatch):
    import pandas as pd
    import lawrag.eval.runner as runner_mod

    target = "14/2022/TT-NHNN"
    fake_df = pd.DataFrame(
        {"qid": [1], "question": ["Hỏi?"], "answer": ["Đáp"], "doc_ids": [[target]], "all_doc_ids": [[target]]}
    )
    monkeypatch.setattr(runner_mod, "load_split", lambda _name: fake_df)

    # 6 chunks of one long document, then 4 other documents, then the target at document rank 6.
    ranked = [Chunk(chunk_id=i, doc_id="99/2020/NĐ-CP", filename="99_2020_NĐ-CP.txt", text="") for i in range(6)]
    ranked += [Chunk(chunk_id=10 + i, doc_id=f"{i}/2021/TT-BTC", filename=f"{i}_2021_TT-BTC.txt", text="") for i in range(4)]
    ranked += [Chunk(chunk_id=20, doc_id=target, filename="14_2022_TT-NHNN.txt", text="")]
    calls: list[int] = []

    def fake_retrieve(_q: str, k: int):
        calls.append(k)
        return [(c, 0.0) for c in ranked[:k]]

    summary = evaluate_retrieval("DOCK", "dev", fake_retrieve, top_k=10, results_dir=tmp_path)
    assert summary["Hit@5"] == 0.0
    assert summary["Hit@10"] == 1.0
    assert summary["MRR@10"] == pytest.approx(1 / 6)
    assert calls[0] == 10 and len(calls) > 1  # had to over-fetch past 10 chunks


def test_e2e_uses_context_metrics_over_labeled_rows_and_guards_config(tmp_path: Path, monkeypatch):
    import pandas as pd
    import lawrag.eval.runner as runner_mod

    target = "14/2022/TT-NHNN"
    fake_df = pd.DataFrame(
        {
            "qid": [1, 2],
            "question": ["Hỏi 1?", "Hỏi 2?"],
            "answer": ["Đáp 1", "Đáp 2"],
            "doc_ids": [[target], []],
            "all_doc_ids": [[target], []],
        }
    )
    monkeypatch.setattr(runner_mod, "load_split", lambda _name: fake_df)
    chunk = Chunk(chunk_id=0, doc_id=target, filename="14_2022_TT-NHNN.txt", text="Điều 1", year=2022)
    cfg = {"experiment_id": "CTX", "seed": 42}

    def run(config):
        return evaluate_e2e(
            "CTX", "dev", lambda _q, _k: [(chunk, 0.0)], lambda q, _c: f"trả lời {q}",
            top_k=5, results_dir=tmp_path, config_dict=config, metric_embedder=_DummyEmbedder("dummy"),
        )

    summary = run(cfg)
    assert "Hit@5" not in summary
    assert summary["ctx_Hit@5"] == 1.0  # averaged over the 1 labeled question, not over 2
    assert summary["n_labeled"] == 1

    with pytest.raises(RuntimeError):
        run({**cfg, "generation": {"max_new_tokens": 512}})


def test_e2e_resume_regenerates_rows_without_chunk_metadata(tmp_path: Path, monkeypatch):
    import pandas as pd
    import lawrag.eval.runner as runner_mod

    target = "145/QĐ-TTG"
    fake_df = pd.DataFrame(
        {"qid": [1], "question": ["Quyết định 145/QĐ-TTg năm 2024?"], "answer": ["Đáp"], "doc_ids": [[target]], "all_doc_ids": [[target]]}
    )
    monkeypatch.setattr(runner_mod, "load_split", lambda _name: fake_df)
    wrong_year = Chunk(chunk_id=0, doc_id=target, filename="145_QĐ-TTg.txt", text="", year=2016)
    calls = {"gen": 0}

    def gen(_q, _c):
        calls["gen"] += 1
        return "x"

    def run():
        return evaluate_e2e(
            "OLD", "dev", lambda _q, _k: [(wrong_year, 0.0)], gen,
            top_k=5, results_dir=tmp_path, metric_embedder=_DummyEmbedder("dummy"),
        )

    assert run()["ctx_Hit@5"] == 0.0
    pred_csv = tmp_path / "OLD_dev_predictions.csv"
    old = pd.read_csv(pred_csv)
    old["retrieved_chunks_json"] = ""
    old.to_csv(pred_csv, index=False)
    assert run()["ctx_Hit@5"] == 0.0
    assert calls["gen"] == 2  # the unreadable row was regenerated, not rescored with another rule


def _one_question(monkeypatch, qid=7):
    import pandas as pd
    import lawrag.eval.runner as runner_mod

    df = pd.DataFrame({"qid": [qid], "question": ["Hỏi?"], "answer": ["Đáp"], "doc_ids": [[]], "all_doc_ids": [[]]})
    monkeypatch.setattr(runner_mod, "load_split", lambda _name: df)


def test_e2e_refuses_checkpoint_without_meta_or_with_other_index(tmp_path: Path, monkeypatch):
    _one_question(monkeypatch)
    chunk = Chunk(chunk_id=0, doc_id="1/2020/TT-BTC", filename="a.txt", text="")

    def run(prov):
        return evaluate_e2e(
            "PROV", "dev", lambda _q, _k: [(chunk, 0.0)], lambda _q, _c: "x",
            top_k=5, results_dir=tmp_path, metric_embedder=_DummyEmbedder("dummy"), provenance=prov,
        )

    run({"chunks_fingerprint": "aaa", "chunker_version": 2})
    run({"chunks_fingerprint": "aaa", "chunker_version": 2})  # same provenance resumes
    with pytest.raises(RuntimeError):
        run({"chunks_fingerprint": "bbb", "chunker_version": 3})
    (tmp_path / "PROV_dev_predictions.csv.meta.json").unlink()
    with pytest.raises(RuntimeError):
        run({"chunks_fingerprint": "aaa", "chunker_version": 2})


def test_e2e_seeds_each_question_with_seed_plus_qid(tmp_path: Path, monkeypatch):
    import random

    _one_question(monkeypatch, qid=7)
    chunk = Chunk(chunk_id=0, doc_id="1/2020/TT-BTC", filename="a.txt", text="")
    seen = []
    evaluate_e2e(
        "SEED", "dev", lambda _q, _k: [(chunk, 0.0)], lambda _q, _c: seen.append(random.random()) or "x",
        top_k=5, results_dir=tmp_path, config_dict={"seed": 42}, metric_embedder=_DummyEmbedder("dummy"),
    )
    random.seed(42 + 7)
    assert seen == [random.random()]


def test_generator_flags_are_independent_and_match_baseline_config():
    import yaml

    from lawrag.generation.llm import HuggingFaceGenerator

    cfg = yaml.safe_load(Path("configs/e0_baseline.yaml").read_text(encoding="utf-8"))["generation"]
    g = HuggingFaceGenerator.from_config(cfg)
    # Effective generation config of Baseline.ipynb (transformers text-generation pipeline defaults)
    assert (g.max_new_tokens, g.do_sample, g.temperature, g.top_k, g.top_p, g.dtype) == (256, True, 0.7, 50, 1.0, "float32")

    class FakeTok:
        def apply_chat_template(self, messages, tokenize, add_generation_prompt):
            return "<chat>" + "|".join(m["role"] + ":" + m["content"] for m in messages)

    chunks = [Chunk(chunk_id=0, doc_id="50/2024/TT-NHNN", filename="x.txt", text="nội dung")]
    for style, chat in (("baseline", False), ("baseline", True), ("legal", False), ("legal", True)):
        gen = HuggingFaceGenerator(prompt_style=style, use_chat_template=chat)
        gen._model, gen._tokenizer = object(), FakeTok()  # skip model loading
        text = gen.build_prompt_text("Câu hỏi?", chunks)
        assert text.startswith("<chat>") == chat
        assert ("Trả lời ngắn gọn và chính xác nhất có thể:" in text) == (style == "baseline")
    base = HuggingFaceGenerator(prompt_style="baseline", use_chat_template=False)
    base._model, base._tokenizer = object(), FakeTok()
    assert base.build_prompt_text("Câu hỏi?", chunks) == format_baseline_prompt("Câu hỏi?", chunks)


def test_ranked_document_keys_match_scoring_dedup():
    from lawrag.eval.retrieval_metrics import ranked_document_keys

    a = Chunk(chunk_id=0, doc_id="47/2024/QĐ-UBND", filename="47_2024_QĐ-UBND.txt", text="", year=2024, place="Bắc Ninh")
    b = Chunk(chunk_id=1, doc_id="47/2024/QĐ-UBND", filename="47_2024_QĐ-UBND_1.txt", text="", year=2024, place="Hà Nội")
    keys = ranked_document_keys([a, b], ["47/2024/QĐ-UBND"], qa_text="Quyết định 47/2024/QĐ-UBND của tỉnh Bắc Ninh")
    assert keys == [("47/2024/QĐ-UBND", "47/2024/QĐ-UBND"), ("47/2024/QĐ-UBND::47_2024_QĐ-UBND_1.txt", None)]


def test_chunks_fingerprint_changes_with_corpus():
    from lawrag.index.dense_faiss import chunks_fingerprint

    c1 = [Chunk(chunk_id=0, doc_id="a", filename="a.txt", text="x"), Chunk(chunk_id=1, doc_id="b", filename="b.txt", text="y")]
    c2 = [Chunk(chunk_id=0, doc_id="a", filename="a.txt", text="x"), Chunk(chunk_id=1, doc_id="c", filename="c.txt", text="y")]
    assert chunks_fingerprint(c1) == chunks_fingerprint(list(c1))
    assert chunks_fingerprint(c1) != chunks_fingerprint(c2)
    assert chunks_fingerprint(c1[:1]) != chunks_fingerprint(c1)
