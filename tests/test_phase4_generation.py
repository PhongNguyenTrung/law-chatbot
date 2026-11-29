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
from lawrag.generation.prompts import LEGAL_SYSTEM_PROMPT, format_legal_prompt
from lawrag.pipeline import RAGPipeline


def test_strip_inline_chunk_prefix_avoids_duplicate_headers_and_handles_inner_brackets():
    raw_text = "[Văn bản: 14/2022/TT-NHNN | THÔNG TƯ [BẢN HỢP NHẤT] | Điều 5]\nĐiều 5. Tiêu chuẩn ngạch kiểm soát viên."
    meta, body = strip_inline_chunk_prefix(raw_text)
    assert meta == "14/2022/TT-NHNN | THÔNG TƯ [BẢN HỢP NHẤT] | Điều 5"
    assert body == "Điều 5. Tiêu chuẩn ngạch kiểm soát viên."

    c = Chunk(chunk_id=0, doc_id="14/2022/TT-NHNN", filename="14_2022_TT-NHNN.txt", text=raw_text, section="Điều 5")
    ctx_raw = format_legal_context([c], context_mode="raw")
    assert ctx_raw.count("14/2022/TT-NHNN") == 1

    ctx_struct = format_legal_context([c], context_mode="structured_reordered")
    assert "=== Tài liệu tham khảo 1 [Văn bản: 14/2022/TT-NHNN | THÔNG TƯ [BẢN HỢP NHẤT] | Điều 5] ===" in ctx_struct
    assert "\nĐiều 5. Tiêu chuẩn ngạch kiểm soát viên." in ctx_struct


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
    assert reordered[0].chunk_id == 0
    assert reordered[-1].chunk_id == 1


def test_prepare_context_chunks_and_prompt_has_no_bracket_placeholders():
    # Ensure no square-bracket placeholders remain inside LEGAL_SYSTEM_PROMPT
    assert "[" not in LEGAL_SYSTEM_PROMPT and "]" not in LEGAL_SYSTEM_PROMPT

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


def test_llm_enforces_strict_under_4b_param_budget_and_chat_token_slice(monkeypatch):
    import contextlib
    import sys
    import types
    import numpy as np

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

    # Lightweight tensor shim so `generate_one` is tested on local CPU without requiring torch installed
    class _FakeTensor:
        def __init__(self, arr):
            self.arr = np.asarray(arr, dtype=np.int64)
            self.shape = self.arr.shape

        def to(self, _dev):
            return self

        def __getitem__(self, idx):
            return self.arr[idx]

    if "torch" not in sys.modules:
        monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(no_grad=contextlib.nullcontext))

    class _GenCfg:
        do_sample = True
        temperature = 0.7
        top_p = 0.8
        top_k = 20
        max_new_tokens = 10
        pad_token_id = 0
        repetition_penalty = 1.0

    captured_cfg = {}

    class _DummyCausalLM:
        device = "cpu"
        generation_config = _GenCfg()

        def generate(self, input_ids, attention_mask=None, generation_config=None, **_kw):
            captured_cfg["cfg"] = generation_config
            return _FakeTensor(np.concatenate([input_ids.arr, [[901, 902]]], axis=1))

    class _DummyTokenizer:
        pad_token_id = 0

        def apply_chat_template(self, messages, tokenize, add_generation_prompt):
            return "<|im_start|>assistant\n"

        def __call__(self, text, return_tensors="pt"):
            return {"input_ids": _FakeTensor([[10, 11, 12]])}

        def decode(self, ids, **_kw):
            vals = [int(x) for x in ids]
            if vals == [901, 902]:
                return " Căn cứ theo Điều 5 quy định như sau:"
            # Simulate 1-char mismatch if full sequence were decoded instead of token-sliced
            return "assistant\nX"

    gen = HuggingFaceGenerator(
        model_id="Qwen/Qwen2.5-3B-Instruct",
        use_chat_template=True,
        return_new_tokens_only=True,
        do_sample=False,
        max_new_tokens=128,
        repetition_penalty=1.05,
    )
    gen._model = _DummyCausalLM()
    gen._tokenizer = _DummyTokenizer()
    ans = gen.generate_one("Hỏi?", [Chunk(chunk_id=0, doc_id="14/2022/TT-NHNN", filename="a.txt", text="Điều 5")])
    assert ans == "Căn cứ theo Điều 5 quy định như sau:"
    assert captured_cfg["cfg"].do_sample is False
    assert (captured_cfg["cfg"].temperature, captured_cfg["cfg"].top_p, captured_cfg["cfg"].top_k) == (1.0, 1.0, 50)
    assert captured_cfg["cfg"].repetition_penalty == pytest.approx(1.05)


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
    e0b = yaml.safe_load((root / "e0b_baseline_clean.yaml").read_text(encoding="utf-8"))
    e5 = yaml.safe_load((root / "e5_doc_boost.yaml").read_text(encoding="utf-8"))
    e5b = yaml.safe_load((root / "e5b_retrieval_e2e.yaml").read_text(encoding="utf-8"))
    e6 = yaml.safe_load((root / "e6_instruct_llm.yaml").read_text(encoding="utf-8"))
    e7 = yaml.safe_load((root / "e7_legal_prompt.yaml").read_text(encoding="utf-8"))
    e8 = yaml.safe_load((root / "e8_max_tokens.yaml").read_text(encoding="utf-8"))
    e9 = yaml.safe_load((root / "e9_context_integration.yaml").read_text(encoding="utf-8"))

    # E0b -> E5b: identical generator (except default context_mode='raw'), retrieval upgraded to E5
    assert e5b["chunking"] == e5["chunking"] and e5b["retrieval"] == e5["retrieval"]
    assert {k: v for k, v in e5b["generation"].items() if k != "context_mode"} == e0b["generation"]

    # E5b -> E6: identical chunking & retrieval, only generator upgraded to Qwen2.5-3B-Instruct
    assert e5b["chunking"] == e6["chunking"] and e5b["retrieval"] == e6["retrieval"]

    # E6 -> E7 -> E8 -> E9: strictly 1 key changes per step
    f6, f7, f8, f9 = map(_flatten_config, (e6, e7, e8, e9))
    assert {k for k in set(f6) | set(f7) if f6.get(k) != f7.get(k)} == {"generation.prompt_style"}
    assert {k for k in set(f7) | set(f8) if f7.get(k) != f8.get(k)} == {"generation.max_new_tokens"}
    assert {k for k in set(f8) | set(f9) if f8.get(k) != f9.get(k)} == {"generation.context_mode"}


def test_rag_pipeline_deduplicates_citation_cards():
    shared = " ".join(f"điều_khoản_{i}" for i in range(30))
    c0 = Chunk(
        chunk_id=0,
        doc_id="14/2022/TT-NHNN",
        filename="14_2022_TT-NHNN.txt",
        text=f"[Văn bản: 14/2022/TT-NHNN | THÔNG TƯ | Điều 7]\n{shared} mục_a",
        section="Điều 7",
        year=2022,
    )
    c1_dup = Chunk(
        chunk_id=1,
        doc_id="14/2022/TT-NHNN",
        filename="14_2022_TT-NHNN.txt",
        text=f"[Văn bản: 14/2022/TT-NHNN | THÔNG TƯ | Điều 7]\n{shared} mục_b",
        section="Điều 7",
        year=2022,
    )
    c2 = Chunk(
        chunk_id=2,
        doc_id="73/2024/NĐ-CP",
        filename="73_2024_NĐ-CP.txt",
        text="[Văn bản: 73/2024/NĐ-CP | NGHỊ ĐỊNH | Điều 3]\nĐiều 3. Mức lương cơ sở là 2.340.000 đồng/tháng.",
        section="Điều 3",
        year=2024,
    )
    pipe = RAGPipeline(
        retrieve_fn=lambda _q, _k: [(c0, 2.5), (c1_dup, 2.4), (c2, 1.8)],
        generate_fn=lambda q, cs: f"Căn cứ theo {cs[0].section} Thông tư {cs[0].doc_id}: trả lời cho '{q}'",
        top_k=5,
        provenance={"retrieval_method": "mock"},
    )
    resp = pipe.answer("Tiêu chuẩn ngạch kiểm soát viên?")
    assert "14/2022/TT-NHNN" in resp.answer
    # Overlapping duplicate c1_dup was filtered out from UI citation cards; ranks renumbered 1, 2
    assert [(c.rank, c.doc_id) for c in resp.citations] == [(1, "14/2022/TT-NHNN"), (2, "73/2024/NĐ-CP")]


def test_half_dtype_uses_float16_on_t4_and_bfloat16_on_ampere(monkeypatch):
    """T4 (sm_75) reports emulated bf16 support; only sm_80+ should get bfloat16."""
    import sys
    import types

    from lawrag import device

    fake = types.SimpleNamespace(bfloat16="bf16", float16="fp16")
    fake.cuda = types.SimpleNamespace(
        is_available=lambda: True,
        is_bf16_supported=lambda *a, **k: True,
        get_device_capability=lambda *a: (7, 5),
    )
    monkeypatch.setitem(sys.modules, "torch", fake)
    assert device.cuda_half_dtype() == "fp16"
    fake.cuda.get_device_capability = lambda *a: (8, 9)
    assert device.cuda_half_dtype() == "bf16"
    fake.cuda.is_available = lambda: False
    assert device.cuda_native_bf16() is False
