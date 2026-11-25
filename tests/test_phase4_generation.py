"""Unit tests for Phase 4 modules: context integration, legal prompts, <4B LLM guard, 1-factor YAML chain & RAGPipeline."""

from pathlib import Path

import pytest
import yaml

from lawrag.chunking.fixed_size import Chunk
from lawrag.generation.context import (
    deduplicate_chunks,
    format_legal_context,
    prepare_context_chunks,
    reorder_lost_in_the_middle,
    strip_inline_chunk_prefix,
)
from lawrag.generation.llm import MAX_ALLOWED_LLM_PARAMS, HuggingFaceGenerator
from lawrag.generation.prompts import format_legal_prompt
from lawrag.pipeline import RAGPipeline


def test_strip_inline_chunk_prefix_avoids_duplicate_headers():
    raw_text = "[Văn bản: 14/2022/TT-NHNN | THÔNG TƯ | Điều 5]\nĐiều 5. Tiêu chuẩn ngạch kiểm soát viên."
    meta, body = strip_inline_chunk_prefix(raw_text)
    assert meta == "14/2022/TT-NHNN | THÔNG TƯ | Điều 5"
    assert body == "Điều 5. Tiêu chuẩn ngạch kiểm soát viên."

    c = Chunk(chunk_id=0, doc_id="14/2022/TT-NHNN", filename="14_2022_TT-NHNN.txt", text=raw_text, section="Điều 5")
    ctx_raw = format_legal_context([c], context_mode="raw")
    # Must NOT have both "[Tài liệu 1..." AND "[Văn bản:..." stacked redundantly in raw mode
    assert ctx_raw.count("14/2022/TT-NHNN") == 1

    ctx_struct = format_legal_context([c], context_mode="structured_reordered")
    assert "=== Tài liệu tham khảo 1 [Văn bản: 14/2022/TT-NHNN | THÔNG TƯ | Điều 5] ===" in ctx_struct
    assert "[Văn bản: 14/2022/TT-NHNN | THÔNG TƯ | Điều 5]\nĐiều 5" not in ctx_struct
    assert "Điều 5. Tiêu chuẩn ngạch kiểm soát viên." in ctx_struct


def test_deduplicate_chunks_drops_overlapping_same_file_windows_but_keeps_distinct_docs():
    shared_body = " ".join(f"từ_khoá_{i}" for i in range(40))
    c1 = Chunk(chunk_id=0, doc_id="6150/TB-BLĐTBXH", filename="6150.txt", text=f"[Văn bản: 6150]\n{shared_body} thêm_một")
    c2 = Chunk(chunk_id=1, doc_id="6150/TB-BLĐTBXH", filename="6150.txt", text=f"[Văn bản: 6150]\n{shared_body} thêm_hai")
    c3 = Chunk(chunk_id=2, doc_id="5015/TB-LĐTBXH", filename="5015.txt", text=f"[Văn bản: 5015]\n{shared_body} thêm_hai")
    out = deduplicate_chunks([c1, c2, c3], jaccard_threshold=0.85)
    assert [c.chunk_id for c in out] == [0, 2]


def test_reorder_lost_in_the_middle_puts_rank1_first_and_rank2_last():
    chunks = [Chunk(chunk_id=i, doc_id=f"{i}/QĐ", filename=f"{i}.txt", text=f"nd {i}") for i in range(5)]
    reordered = reorder_lost_in_the_middle(chunks)
    assert [c.chunk_id for c in reordered] == [0, 2, 4, 3, 1]
    assert reordered[0].chunk_id == 0  # Rank #1 at primacy position
    assert reordered[-1].chunk_id == 1  # Rank #2 at recency position (immediately above question)


def test_prepare_context_chunks_and_prompt_modes():
    chunks = [
        Chunk(chunk_id=i, doc_id=f"{i + 1}/2022/TT-NHNN", filename=f"{i}.txt", text=f"[Văn bản: {i + 1}/2022/TT-NHNN]\nNội dung đoạn {i}")
        for i in range(4)
    ]
    raw_order = prepare_context_chunks(chunks, context_mode="raw")
    assert [c.chunk_id for c in raw_order] == [0, 1, 2, 3]

    struct_order = prepare_context_chunks(chunks, context_mode="structured_reordered")
    assert [c.chunk_id for c in struct_order] == [0, 2, 3, 1]

    msgs = format_legal_prompt("Câu hỏi pháp lý?", struct_order, context_mode="structured_reordered")
    assert msgs[0]["role"] == "system" and "KHÔNG tự bịa đặt" in msgs[0]["content"]
    assert "=== Tài liệu tham khảo 1" in msgs[1]["content"]


def test_llm_enforces_strict_under_4b_param_budget():
    class _FakeParam:
        def __init__(self, n: int):
            self._n = n

        def numel(self) -> int:
            return self._n

    class _FakeModel:
        def __init__(self, total: int):
            self._p = [_FakeParam(total)]

        def parameters(self):
            return self._p

    assert HuggingFaceGenerator.check_param_budget(_FakeModel(3_090_000_000), "Qwen/Qwen2.5-3B-Instruct") == 3_090_000_000
    with pytest.raises(ValueError, match="4B limit"):
        HuggingFaceGenerator.check_param_budget(_FakeModel(MAX_ALLOWED_LLM_PARAMS), "Qwen/Qwen3-4B")
    with pytest.raises(ValueError, match="4B limit"):
        HuggingFaceGenerator.check_param_budget(_FakeModel(4_020_000_000), "Qwen/Qwen3-4B")


def _flatten_config(d: dict, prefix: str = "") -> dict[str, object]:
    out: dict[str, object] = {}
    for k, v in d.items():
        if k == "experiment_id":
            continue
        full = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            out.update(_flatten_config(v, full))
        else:
            out[full] = v
    return out


def test_phase4_configs_change_strictly_one_factor_per_step():
    root = Path(__file__).resolve().parents[1] / "configs"
    e6 = _flatten_config(yaml.safe_load((root / "e6_instruct_llm.yaml").read_text(encoding="utf-8")))
    e7 = _flatten_config(yaml.safe_load((root / "e7_legal_prompt.yaml").read_text(encoding="utf-8")))
    e8 = _flatten_config(yaml.safe_load((root / "e8_max_tokens.yaml").read_text(encoding="utf-8")))
    e9 = _flatten_config(yaml.safe_load((root / "e9_context_integration.yaml").read_text(encoding="utf-8")))

    diff_6_7 = {k for k in set(e6) | set(e7) if e6.get(k) != e7.get(k)}
    diff_7_8 = {k for k in set(e7) | set(e8) if e7.get(k) != e8.get(k)}
    diff_8_9 = {k for k in set(e8) | set(e9) if e8.get(k) != e9.get(k)}

    assert diff_6_7 == {"generation.prompt_style"}
    assert diff_7_8 == {"generation.max_new_tokens"}
    assert diff_8_9 == {"generation.context_mode"}


def test_rag_pipeline_end_to_end_smoke():
    c0 = Chunk(
        chunk_id=0,
        doc_id="14/2022/TT-NHNN",
        filename="14_2022_TT-NHNN.txt",
        text="[Văn bản: 14/2022/TT-NHNN | THÔNG TƯ | Điều 7]\nĐiều 7. Ngạch Kiểm soát viên ngân hàng.",
        section="Điều 7",
        year=2022,
    )
    pipe = RAGPipeline(
        retrieve_fn=lambda _q, _k: [(c0, 2.345)],
        generate_fn=lambda q, cs: f"Căn cứ theo {cs[0].section} Thông tư {cs[0].doc_id}: trả lời cho '{q}'",
        top_k=5,
        provenance={"retrieval_method": "mock"},
    )
    resp = pipe.answer("Tiêu chuẩn ngạch kiểm soát viên?")
    assert "14/2022/TT-NHNN" in resp.answer
    assert len(resp.citations) == 1
    assert resp.citations[0].doc_id == "14/2022/TT-NHNN"
    assert resp.citations[0].body == "Điều 7. Ngạch Kiểm soát viên ngân hàng."
    assert resp.latency_sec >= 0.0
