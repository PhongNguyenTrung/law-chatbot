"""Unit tests for Phase 5 Gradio Demo (`app/gradio_app.py`)."""

from __future__ import annotations

import sys
import types

from app.gradio_app import (
    DEMO_EXAMPLES,
    build_gradio_blocks,
    format_status_banner,
    highlight_query_terms_html,
    render_citations_html,
    run_demo_query,
)
from lawrag.chunking.fixed_size import Chunk
from lawrag.pipeline import CitationItem, RAGPipeline


def test_demo_examples_are_well_formed():
    assert len(DEMO_EXAMPLES) >= 8
    for row in DEMO_EXAMPLES:
        assert len(row) == 2
        assert isinstance(row[0], str) and len(row[0]) > 20
        assert isinstance(row[1], int) and 1 <= row[1] <= 10


def test_highlight_query_terms_escapes_html_and_marks_doc_ids():
    malicious_text = "Căn cứ <script>alert(1)</script> Thông tư 14/2022/TT-NHNN quy định kiểm soát viên."
    out = highlight_query_terms_html(malicious_text, "Theo Thông tư 14/2022/TT-NHNN kiểm soát viên")
    assert "<script>" not in out
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in out
    assert "<mark" in out and "14/2022/TT-NHNN</mark>" in out


def test_render_citations_html_and_status_banner():
    empty_html = render_citations_html([])
    assert "Chưa có đoạn văn bản" in empty_html

    items = [
        CitationItem(
            rank=1,
            doc_id="595/QĐ-BHXH",
            section="Điều 43",
            year=2017,
            score=4.125,
            header="595/QĐ-BHXH (năm 2017) | QUYẾT ĐỊNH | Điều 43",
            body="Điều 43. Hoàn trả bảo hiểm xã hội đóng trùng <tag>.",
        ),
        CitationItem(
            rank=2,
            doc_id="14/2022/TT-NHNN",
            section="Điều 7",
            year=2022,
            score=3.5,
            header="14/2022/TT-NHNN | THÔNG TƯ | Điều 7",
            body="Điều 7. Ngạch kiểm soát viên ngân hàng.",
        ),
    ]
    banner = format_status_banner(items, latency_sec=1.85, retrieval_only=False)
    assert "`1,85s`" in banner
    assert "`595/QĐ-BHXH (2017)`" in banner
    assert "`14/2022/TT-NHNN`" in banner

    html_out = render_citations_html(items, query="hoàn trả bảo hiểm")
    assert "<details open" in html_out
    assert "&lt;tag&gt;" in html_out
    assert "4,1250" in html_out


def test_run_demo_query_handles_empty_retrieval_only_and_full_rag():
    c0 = Chunk(
        chunk_id=0,
        doc_id="73/2024/NĐ-CP",
        filename="73_2024_NĐ-CP.txt",
        text="[Văn bản: 73/2024/NĐ-CP | NGHỊ ĐỊNH | Điều 3]\nĐiều 3. Mức lương cơ sở là 2.340.000 đồng/tháng.",
        section="Điều 3",
        year=2024,
    )
    pipe = RAGPipeline(
        retrieve_fn=lambda _q, _k: [(c0, 3.21)],
        generate_fn=lambda _q, cs: f"Căn cứ theo {cs[0].section} Nghị định {cs[0].doc_id}, mức lương cơ sở là 2.340.000 đồng/tháng.",
        top_k=5,
        provenance={"retrieval_method": "hybrid_rerank", "reranker_model": "BAAI/bge-reranker-v2-m3", "n_chunks": 682687},
    )

    # 1) Empty question guard
    st_empty, ans_empty, _ = run_demo_query(pipe, "   ")
    assert "Vui lòng nhập câu hỏi" in st_empty
    assert "Chưa có câu hỏi" in ans_empty

    # 2) Retrieval-only mode
    st_ret, ans_ret, cit_ret = run_demo_query(pipe, "Mức lương cơ sở 2024?", top_k=3, retrieval_only=True)
    assert "Chỉ truy hồi ngữ cảnh" in st_ret
    assert "retrieval-only" in ans_ret
    assert "73/2024/NĐ-CP" in cit_ret

    # 3) Full End-to-End mode
    st_full, ans_full, cit_full = run_demo_query(pipe, "Mức lương cơ sở 2024?", top_k=5, retrieval_only=False)
    assert "Đầu-cuối RAG + LLM" in st_full
    assert "2.340.000 đồng/tháng" in ans_full
    assert "73/2024/NĐ-CP" in cit_full


def test_build_gradio_blocks_with_stub_when_gradio_not_installed(monkeypatch):
    c0 = Chunk(chunk_id=0, doc_id="14/2022/TT-NHNN", filename="14.txt", text="Điều 1.")
    pipe = RAGPipeline(
        retrieve_fn=lambda _q, _k: [(c0, 1.0)],
        generate_fn=lambda _q, _cs: "Trả lời thử",
        top_k=5,
        provenance={"retrieval_method": "hybrid_rerank", "n_chunks": 682687},
    )

    if "gradio" not in sys.modules:
        class _Ctx:
            def __init__(self, *args, **kwargs):
                self.kwargs = kwargs

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def click(self, *args, **kwargs):
                return None

            def submit(self, *args, **kwargs):
                return None

        fake_gr = types.SimpleNamespace(
            Blocks=_Ctx,
            Row=_Ctx,
            Column=_Ctx,
            Markdown=lambda *a, **kw: _Ctx(*a, **kw),
            Textbox=lambda *a, **kw: _Ctx(*a, **kw),
            Slider=lambda *a, **kw: _Ctx(*a, **kw),
            Button=lambda *a, **kw: _Ctx(*a, **kw),
            Examples=lambda *a, **kw: _Ctx(*a, **kw),
            HTML=lambda *a, **kw: _Ctx(*a, **kw),
            themes=types.SimpleNamespace(Soft=lambda: "soft"),
        )
        monkeypatch.setitem(sys.modules, "gradio", fake_gr)

    demo = build_gradio_blocks(pipe, config_label="E9_context_integration")
    assert demo is not None
