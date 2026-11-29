"""Unit tests for Phase 5 Gradio Demo (`app/gradio_app.py`) and all Colab notebook syntax."""

from __future__ import annotations

import ast
import json
import re
import sys
import types
from pathlib import Path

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
from lawrag.retrieval.doc_filter import build_law_title_entries_from_chunks, extract_query_doc_hints

ROOT = Path(__file__).resolve().parents[1]


def test_demo_examples_are_well_formed():
    assert len(DEMO_EXAMPLES) >= 8
    for row in DEMO_EXAMPLES:
        assert len(row) == 2
        assert isinstance(row[0], str) and len(row[0]) > 20
        assert isinstance(row[1], int) and 1 <= row[1] <= 10


def test_highlight_query_terms_escapes_html_without_breaking_entities_and_handles_unicode_dash():
    malicious_text = 'Căn cứ <script>alert(1)</script> "Kiểm soát viên" & Thông tư 14/2022/TT-NHNN.'
    out = highlight_query_terms_html(
        malicious_text,
        "Theo Thông tư 14/2022/TT\u2011NHNN mẫu quot và amp kiểm soát",
    )
    assert "<script>" not in out
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in out
    # HTML entities `&quot;` and `&amp;` MUST remain intact even when query contains "quot" and "amp"!
    assert out.count("&quot;") == 2 and "viên&quot;" in out
    assert "&amp;" in out
    assert "&<mark" not in out
    # Document ID with U+2011 in query still highlights the ASCII-hyphenated ID in passage text
    assert "14/2022/TT-NHNN</mark>" in out


def test_chunk_derived_law_title_fallback_works_without_corpus_dir():
    c_labor = Chunk(
        chunk_id=0,
        doc_id="45/2019/QH14",
        filename="45_2019_QH14.txt",
        text="[Văn bản: 45/2019/QH14 | BỘ LUẬT LAO ĐỘNG | Điều 98]\nĐiều 98. Tiền lương làm thêm giờ.",
        year=2019,
    )
    c_union = Chunk(
        chunk_id=1,
        doc_id="50/2024/QH15",
        filename="50_2024_QH15.txt",
        text="[Văn bản: 50/2024/QH15 | LUẬT CÔNG ĐOÀN | Điều 18]\nĐiều 18. Quyền đoàn viên.",
        year=2024,
    )
    entries = build_law_title_entries_from_chunks({"45/2019/QH14": [c_labor], "50/2024/QH15": [c_union]})
    hints = extract_query_doc_hints(
        "Người lao động đi làm thêm giờ theo Bộ luật Lao động 2019 và Luật Công đoàn năm 2024?",
        corpus_dir=None,
        fallback_entries=entries,
    )
    assert hints == {"45/2019/QH14": 2019, "50/2024/QH15": 2024}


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
    assert "1,85 giây" in banner
    assert '<span class="lr-doc-ref">595/QĐ-BHXH (2017)</span>' in banner
    assert '<span class="lr-doc-ref">14/2022/TT-NHNN</span>' in banner
    assert "Văn bản đối chiếu (2)" in banner

    html_out = render_citations_html(items, query="hoàn trả bảo hiểm")
    assert "<details open" in html_out
    assert "&lt;tag&gt;" in html_out
    assert "4,1250" in html_out
    assert "Điều 43, năm 2017" in html_out
    # No machine-made chrome: zero-padded ranks, dot-separated meta lines
    assert "01." not in html_out and " · " not in html_out

    # Document IDs from the corpus are text, never markup
    hostile = CitationItem(rank=1, doc_id="<b>x</b>", section=None, year=None, score=1.0, header="h", body="b")
    assert "<b>x</b>" not in format_status_banner([hostile], 0.1)
    assert "<b>x</b>" not in render_citations_html([hostile])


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
        provenance={
            "retrieval_method": "hybrid_rerank",
            "reranker_model": "BAAI/bge-reranker-v2-m3",
            "n_chunks": 682687,
            "generator_model": "Qwen/Qwen2.5-3B-Instruct",
        },
    )

    st_empty, ans_empty, _ = run_demo_query(pipe, "   ")
    assert "Vui lòng nhập câu hỏi" in st_empty
    assert "Chưa có câu hỏi" in ans_empty

    st_ret, ans_ret, cit_ret = run_demo_query(pipe, "Mức lương cơ sở 2024?", top_k=3, retrieval_only=True)
    assert "Chỉ truy hồi" in st_ret
    assert "retrieval-only" in ans_ret
    assert "73/2024/NĐ-CP" in cit_ret

    st_full, ans_full, cit_full = run_demo_query(pipe, "Mức lương cơ sở 2024?", top_k=5, retrieval_only=False)
    assert "Truy hồi và sinh câu trả lời" in st_full
    assert "2.340.000 đồng/tháng" in ans_full
    assert "73/2024/NĐ-CP" in cit_full


def test_build_gradio_blocks_reflects_actual_model_and_has_unindented_header(monkeypatch):
    c0 = Chunk(chunk_id=0, doc_id="14/2022/TT-NHNN", filename="14.txt", text="Điều 1.")
    pipe = RAGPipeline(
        retrieve_fn=lambda _q, _k: [(c0, 1.0)],
        generate_fn=lambda _q, _cs: "Trả lời thử",
        top_k=5,
        provenance={"retrieval_method": "bm25", "n_chunks": 682687, "generator_model": "Qwen/Qwen1.5-1.8B"},
    )

    recorded_markdown: list[str] = []

    class _Ctx:
        def __init__(self, *args, **kwargs):
            if args and isinstance(args[0], str):
                recorded_markdown.append(args[0])
            elif "value" in kwargs and isinstance(kwargs["value"], str):
                recorded_markdown.append(kwargs["value"])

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
        Markdown=_Ctx,
        Textbox=_Ctx,
        Slider=_Ctx,
        Button=_Ctx,
        Examples=_Ctx,
        HTML=_Ctx,
        themes=types.SimpleNamespace(Soft=lambda: "soft"),
    )
    monkeypatch.setitem(sys.modules, "gradio", fake_gr)

    build_gradio_blocks(pipe, config_label="E5b", retrieval_only=False)
    joined_md = "\n".join(recorded_markdown)
    assert any(m.startswith("# Tra cứu & Giải đáp Pháp luật Tiếng Việt") for m in recorded_markdown)
    assert "Qwen/Qwen1.5-1.8B" in joined_md
    assert "682.687 đoạn" in joined_md
    # Ensure zero AI-slop decorative emojis in the UI chrome
    for banned_emoji in ("⚖️", "🔍", "📝", "📚", "⚠️", "🚀", "✨"):
        assert banned_emoji not in joined_md
    # No tracked-capital eyebrows or dot-separated meta lines
    assert "PHIẾU TRA CỨU" not in joined_md and "&nbsp;·&nbsp;" not in joined_md

    recorded_markdown.clear()
    build_gradio_blocks(pipe, config_label="E3a", retrieval_only=True)
    assert any("Tắt (--retrieval-only)" in m for m in recorded_markdown)


def test_all_colab_notebooks_have_valid_python_syntax():
    nb_files = sorted((ROOT / "notebooks").glob("*.ipynb"))
    assert len(nb_files) >= 5
    magic_re = re.compile(r"^([ \t]*)[!%].*$")
    for nb_path in nb_files:
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        for cell_idx, cell in enumerate(nb.get("cells", [])):
            if cell.get("cell_type") != "code":
                continue
            raw_code = "".join(cell.get("source", []))
            sanitized_lines = [magic_re.sub(r"\1pass", ln) for ln in raw_code.splitlines()]
            sanitized = "\n".join(sanitized_lines)
            try:
                ast.parse(sanitized, filename=f"{nb_path.name}#cell{cell_idx}")
            except SyntaxError as exc:
                raise AssertionError(f"SyntaxError in {nb_path.name} cell {cell_idx}: {exc}") from exc
