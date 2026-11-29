"""Interactive Gradio Demo for LawRAG — Vietnamese Legal Question Answering (Phase 5).

Features:
- Powered by `RAGPipeline` (default `configs/e9_context_integration.yaml`: Hybrid BM25s + `pyvi` +
  `vietnamese-bi-encoder` + Weighted RRF + `bge-reranker-v2-m3` + Year-verified DocID Boost +
  `Qwen/Qwen2.5-3B-Instruct` `< 4B` with Lost-in-the-Middle context ordering).
- Displays structured legal answer, response latency, unique cited document badges, and
  expandable HTML-escaped statutory passage cards with query-term highlighting.
- Supports `--retrieval-only` mode so passage search can be inspected instantaneously on CPU
  even without loading the 3B LLM, alongside full End-to-End GPU generation.
- System-boundary safe (AGENTS.md Rule 2): never imports evaluation datasets or label modules.

Usage:
    python app/gradio_app.py --config configs/e9_context_integration.yaml [--share] [--port 7860]
    python app/gradio_app.py --config configs/e3a_bm25_only.yaml --retrieval-only
"""

from __future__ import annotations

import argparse
import html
import inspect
import re
import sys
import time
import unicodedata
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from lawrag.chunking.fixed_size import Chunk
from lawrag.config import PROJECT_ROOT, get_paths
from lawrag.generation.context import deduplicate_chunks, strip_inline_chunk_prefix
from lawrag.pipeline import CitationItem, RAGPipeline, RAGResponse

DEFAULT_DEMO_CONFIG = PROJECT_ROOT / "configs" / "e8_max_tokens.yaml"

# Curated demonstration questions authored directly from statutes in the legal corpus
# (plus 1 out-of-corpus question to showcase grounded transparency without hallucination).
DEMO_EXAMPLES: list[list[object]] = [
    [
        "Ngạch Kiểm soát viên ngân hàng yêu cầu những tiêu chuẩn nào về trình độ đào tạo và năng lực chuyên môn, nghiệp vụ theo Thông tư 14/2022/TT-NHNN?",
        5,
    ],
    [
        "Nguyên tắc xếp lương đối với các ngạch công chức chuyên ngành Ngân hàng được quy định như thế nào tại Thông tư 14/2022/TT-NHNN?",
        5,
    ],
    [
        "Mức lương cơ sở áp dụng từ ngày 01/7/2024 đối với cán bộ, công chức, viên chức và lực lượng vũ trang là bao nhiêu theo Nghị định 73/2024/NĐ-CP?",
        5,
    ],
    [
        "Lịch nghỉ Tết Âm lịch và nghỉ lễ Quốc khánh năm 2025 đối với cán bộ, công chức, viên chức và người lao động được hướng dẫn cụ thể ra sao tại Thông báo 6150/TB-BLĐTBXH?",
        5,
    ],
    [
        "Người lao động đi làm thêm giờ vào ngày nghỉ lễ, tết hoặc ngày nghỉ có hưởng lương thì được trả lương ít nhất bằng bao nhiêu phần trăm theo Bộ luật Lao động 2019?",
        5,
    ],
    [
        "Đoàn viên công đoàn có những quyền gì theo quy định của Luật Công đoàn năm 2024?",
        5,
    ],
    [
        "Các hành vi nào bị nghiêm cấm trong lĩnh vực bảo hiểm xã hội theo Luật Bảo hiểm xã hội năm 2024?",
        5,
    ],
    [
        "Trường hợp một người có từ 2 sổ bảo hiểm xã hội trở lên và có thời gian đóng BHXH trùng nhau thì việc hoàn trả được xử lý theo quy định nào?",
        5,
    ],
    [
        "Thông tư 50/2024/TT-NHNN quy định những yêu cầu bảo mật nào đối với hệ thống Online Banking từ năm 2025?",
        5,
    ],
]

_VI_STOPWORDS = frozenset(
    {
        "là",
        "và",
        "của",
        "có",
        "những",
        "các",
        "được",
        "trong",
        "theo",
        "cho",
        "với",
        "như",
        "thế",
        "nào",
        "gì",
        "ra",
        "sao",
        "tại",
        "về",
        "khi",
        "đối",
        "từ",
        "đến",
        "hay",
        "hoặc",
        "thì",
        "một",
        "này",
    }
)
_UNICODE_DASH_RE = re.compile(r"[\u2010-\u2015\u2212]")
_QUERY_TERM_RE = re.compile(
    r"[0-9a-zàáảãạăằắẳẵặâầấẩẫậèéẻẽẹêếềểễệìíỉĩịòóỏõọôốồổỗộơớờởỡợùúủũụưứừửữựỳýỷỹỵđ/-]{2,}",
    re.IGNORECASE,
)


LAWRAG_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Be+Vietnam+Pro:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&family=Newsreader:ital,opsz,wght@0,6..72,400;0,6..72,600;1,6..72,400&display=swap');

:root {
  --lr-bg: #f7f6f2;
  --lr-surface: #ffffff;
  --lr-surface-alt: #f1efe9;
  --lr-ink: #18181b;
  --lr-ink-secondary: #52525b;
  --lr-ink-muted: #71717a;
  --lr-border: #d6d3cb;
  --lr-border-strong: #a8a29e;
  --lr-accent: #1e3a5f;
  --lr-seal: #7f1d1d;
  --lr-mark-bg: #fef3c7;
  --lr-mark-border: #d97706;
}

.dark {
  --lr-bg: #141413;
  --lr-surface: #1c1b19;
  --lr-surface-alt: #252421;
  --lr-ink: #eceae4;
  --lr-ink-secondary: #b5b0a6;
  --lr-ink-muted: #8c867c;
  --lr-border: #33312d;
  --lr-border-strong: #4a4740;
  --lr-accent: #93c5fd;
  --lr-seal: #fca5a5;
  --lr-mark-bg: rgba(217, 119, 6, 0.28);
  --lr-mark-border: #f59e0b;
}

.gradio-container {
  background: var(--lr-bg) !important;
  font-family: 'Be Vietnam Pro', -apple-system, BlinkMacSystemFont, sans-serif !important;
  color: var(--lr-ink) !important;
  max-width: 1260px !important;
}

.lr-masthead {
  border-top: 3px solid var(--lr-seal);
  border-bottom: 1px solid var(--lr-border);
  padding: 14px 2px 12px 2px;
  margin-bottom: 14px;
}

.lr-masthead p, .lr-masthead h1 {
  margin: 0 !important;
}

.lr-masthead h1 {
  font-family: 'Newsreader', Georgia, serif !important;
  font-size: 1.65rem !important;
  font-weight: 600 !important;
  letter-spacing: -0.01em;
  color: var(--lr-ink) !important;
  line-height: 1.25 !important;
  margin-bottom: 6px !important;
}

.lr-section-heading {
  font-size: 0.74rem !important;
  font-weight: 600 !important;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: var(--lr-ink-secondary) !important;
  border-bottom: 1px solid var(--lr-border);
  padding-bottom: 6px;
  margin: 12px 0 8px 0 !important;
}

.lr-status-strip {
  background: var(--lr-surface-alt);
  border: 1px solid var(--lr-border);
  border-radius: 3px;
  padding: 8px 12px !important;
  font-size: 0.84rem !important;
  color: var(--lr-ink-secondary) !important;
}

.lr-status-strip p {
  margin: 0 !important;
}

.lr-status-strip code, .lr-masthead code {
  font-family: 'IBM Plex Mono', monospace !important;
  font-size: 0.8rem !important;
  background: var(--lr-surface) !important;
  border: 1px solid var(--lr-border) !important;
  border-radius: 2px !important;
  padding: 1px 5px !important;
}

.lr-answer-sheet {
  background: var(--lr-surface);
  border: 1px solid var(--lr-border);
  border-left: 3px solid var(--lr-accent);
  border-radius: 2px;
  padding: 16px 20px !important;
  font-size: 0.96rem !important;
  line-height: 1.75 !important;
  color: var(--lr-ink) !important;
  min-height: 120px;
}

.lr-empty-box {
  padding: 14px 16px;
  border: 1px dashed var(--lr-border-strong);
  border-radius: 2px;
  color: var(--lr-ink-muted);
  font-size: 0.88rem;
  background: var(--lr-surface);
}

details.lr-clause {
  margin-bottom: 8px;
  border: 1px solid var(--lr-border);
  border-radius: 2px;
  background: var(--lr-surface);
}

details.lr-clause > summary {
  cursor: pointer;
  padding: 9px 14px;
  background: var(--lr-surface-alt);
  color: var(--lr-ink);
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
  align-items: baseline;
  font-size: 0.86rem;
  list-style: none;
}

details.lr-clause > summary::-webkit-details-marker {
  display: none;
}

.lr-rank {
  font-family: 'IBM Plex Mono', monospace;
  font-size: 0.78rem;
  font-weight: 500;
  color: var(--lr-seal);
  min-width: 24px;
}

.lr-docid {
  font-family: 'IBM Plex Mono', monospace;
  font-size: 0.86rem;
  font-weight: 600;
  color: var(--lr-accent);
}

.lr-meta-sep {
  color: var(--lr-ink-secondary);
  font-size: 0.82rem;
}

.lr-score {
  margin-left: auto;
  font-family: 'IBM Plex Mono', monospace;
  color: var(--lr-ink-muted);
  font-size: 0.78rem;
}

.lr-clause-body {
  padding: 13px 16px 15px 16px;
  border-top: 1px solid var(--lr-border);
  font-family: 'Newsreader', Georgia, serif;
  font-size: 1rem;
  line-height: 1.76;
  color: var(--lr-ink);
}

.lr-clause-hdr {
  font-family: 'Be Vietnam Pro', sans-serif;
  font-size: 0.76rem;
  color: var(--lr-ink-muted);
  margin-bottom: 8px;
  padding-bottom: 6px;
  border-bottom: 1px dashed var(--lr-border);
}

mark.lr-mark {
  background: var(--lr-mark-bg);
  color: inherit;
  padding: 0 2px;
  border-bottom: 1px solid var(--lr-mark-border);
  border-radius: 1px;
}

button.primary {
  background: var(--lr-accent) !important;
  border: 1px solid var(--lr-accent) !important;
  color: #ffffff !important;
  border-radius: 3px !important;
  font-weight: 500 !important;
  box-shadow: none !important;
}

.dark button.primary {
  background: #2563eb !important;
  border-color: #2563eb !important;
}

button.secondary {
  border-radius: 3px !important;
  box-shadow: none !important;
}
"""


def highlight_query_terms_html(raw_text: str, query: str, max_terms: int = 12) -> str:
    """Match non-stopword query terms on raw text FIRST, then HTML-escape each slice safely.

    Matching before escaping prevents query tokens like `quot` or `amp` from corrupting
    HTML entities (`&quot;`, `&amp;`), while guaranteeing 100% XSS safety on every fragment.
    """
    text_norm = _UNICODE_DASH_RE.sub("-", unicodedata.normalize("NFC", str(raw_text)))
    q_norm = _UNICODE_DASH_RE.sub("-", unicodedata.normalize("NFC", str(query))).lower()
    terms: list[str] = []
    for tok in _QUERY_TERM_RE.findall(q_norm):
        if tok not in _VI_STOPWORDS and len(tok) >= 3 and tok not in terms:
            terms.append(tok)
    if not terms:
        return html.escape(text_norm).replace("\n", "<br>")

    # Sort longest first so document IDs like "14/2022/tt-nhnn" match before substrings
    terms = sorted(terms, key=len, reverse=True)[:max_terms]
    pat = re.compile(r"(?<!\w)(?:" + "|".join(re.escape(t) for t in terms) + r")(?!\w)", re.IGNORECASE)

    out_parts: list[str] = []
    last = 0
    for m in pat.finditer(text_norm):
        out_parts.append(html.escape(text_norm[last : m.start()]))
        out_parts.append(f'<mark class="lr-mark">{html.escape(m.group(0))}</mark>')
        last = m.end()
    out_parts.append(html.escape(text_norm[last:]))
    return "".join(out_parts).replace("\n", "<br>")


def format_status_banner(citations: list[CitationItem], latency_sec: float, retrieval_only: bool = False) -> str:
    """Format a concise metadata strip summarizing latency and unique retrieved document IDs."""
    seen_docs: list[str] = []
    for c in citations:
        label = f"{c.doc_id} ({c.year})" if (c.year and str(c.year) not in c.doc_id) else c.doc_id
        if label and label not in seen_docs:
            seen_docs.append(label)
    docs_str = ", ".join(f"`{d}`" for d in seen_docs) if seen_docs else "*(không tìm thấy)*"
    mode_tag = "Chỉ truy hồi ngữ cảnh (CPU)" if retrieval_only else "Đầu-cuối RAG + LLM (< 4B)"
    latency_vi = f"{latency_sec:.2f}".replace(".", ",")
    return (
        f"Chế độ: **{mode_tag}** &nbsp;·&nbsp; "
        f"Thời gian: `{latency_vi}s` &nbsp;·&nbsp; "
        f"Văn bản đối chiếu ({len(seen_docs)}): {docs_str}"
    )


def render_citations_html(citations: list[CitationItem], query: str = "") -> str:
    """Render retrieved `CitationItem` objects as clean statutory dossier `<details>` items."""
    if not citations:
        return '<div class="lr-empty-box">Chưa có đoạn văn bản pháp luật nào được truy hồi.</div>'

    cards: list[str] = []
    for item in citations:
        open_attr = " open" if item.rank <= 2 else ""
        doc_badge = html.escape(item.doc_id or "Không rõ số hiệu")
        meta_parts: list[str] = []
        if item.year:
            meta_parts.append(f"Năm {item.year}")
        if item.section:
            meta_parts.append(html.escape(item.section))
        meta_html = (
            f'<span class="lr-meta-sep">{" · ".join(meta_parts)}</span>'
            if meta_parts
            else ""
        )
        score_vi = f"{item.score:.4f}".replace(".", ",")
        hdr_escaped = html.escape(item.header)
        body_html = highlight_query_terms_html(item.body, query)
        cards.append(
            f'<details{open_attr} class="lr-clause">'
            f"<summary>"
            f'<span class="lr-rank">{item.rank:02d}.</span>'
            f'<span class="lr-docid">{doc_badge}</span>'
            f"{meta_html}"
            f'<span class="lr-score">Điểm xếp hạng: {score_vi}</span>'
            f"</summary>"
            f'<div class="lr-clause-body">'
            f'<div class="lr-clause-hdr">{hdr_escaped}</div>'
            f"<div>{body_html}</div>"
            f"</div>"
            f"</details>"
        )
    return "\n".join(cards)


def _citations_from_scored_chunks(scored_chunks: list[tuple[Chunk, float]]) -> list[CitationItem]:
    raw_chunks = [c for c, _ in scored_chunks]
    dedup_ids = {c.chunk_id for c in deduplicate_chunks(raw_chunks)}
    items: list[CitationItem] = []
    rank_num = 0
    for chunk, score in scored_chunks:
        if chunk.chunk_id not in dedup_ids:
            continue
        rank_num += 1
        inline_meta, body = strip_inline_chunk_prefix(chunk.text)
        items.append(
            CitationItem(
                rank=rank_num,
                doc_id=chunk.doc_id,
                section=chunk.section,
                year=chunk.year,
                score=round(float(score), 4),
                header=inline_meta or chunk.doc_id or chunk.filename,
                body=body,
            )
        )
    return items


def run_demo_query(
    pipeline: RAGPipeline,
    question: str,
    top_k: int = 5,
    retrieval_only: bool = False,
) -> tuple[str, str, str]:
    """Execute one user query and return `(status_markdown, answer_markdown, citations_html)`."""
    q = str(question or "").strip()
    if not q:
        return (
            "Vui lòng nhập câu hỏi pháp luật hoặc chọn một câu hỏi tham khảo bên dưới.",
            "*(Chưa có câu hỏi)*",
            render_citations_html([]),
        )

    k = max(1, min(int(top_k), 15))
    if retrieval_only or pipeline.generate_fn is None:
        t0 = time.time()
        scored = pipeline.retrieve(q, top_k=k)
        elapsed = round(time.time() - t0, 3)
        citations = _citations_from_scored_chunks(scored)
        status_md = format_status_banner(citations, elapsed, retrieval_only=True)
        ans_md = (
            "*(Đang chạy ở chế độ `--retrieval-only` không nạp LLM. "
            "Xem danh sách các điều khoản pháp luật truy hồi được ở phần bên dưới.)*"
        )
        return status_md, ans_md, render_citations_html(citations, query=q)

    resp: RAGResponse = pipeline.answer(q, top_k=k)
    status_md = format_status_banner(resp.citations, resp.latency_sec, retrieval_only=False)
    return status_md, resp.answer, render_citations_html(resp.citations, query=q)


def build_gradio_blocks(
    pipeline: RAGPipeline,
    config_label: str = "E8_max_tokens",
    retrieval_only: bool = False,
):
    """Construct an editorial Vietnamese legal reference `Blocks` interface (Gradio 4.x/5.x/6.x)."""
    import gradio as gr

    prov = pipeline.provenance
    ret_desc = prov.get("retrieval_method", "hybrid_rerank")
    reranker_desc = prov.get("reranker_model") or "không dùng"
    n_chunks = prov.get("n_chunks", 0)
    n_chunks_vi = f"{int(n_chunks):,}".replace(",", ".") if n_chunks else "N/A"
    if retrieval_only or pipeline.generate_fn is None:
        gen_desc = "Tắt (--retrieval-only)"
    else:
        gen_model = prov.get("generator_model") or "LLM (< 4B)"
        gen_desc = f"{gen_model} (< 4B tham số)"

    init_params = inspect.signature(gr.Blocks.__init__).parameters
    blocks_kwargs: dict = {"title": "Tra cứu & Giải đáp Pháp luật Tiếng Việt"}
    if "theme" in init_params:
        theme_cls = getattr(gr.themes, "Base", getattr(gr.themes, "Soft", None))
        if theme_cls is not None:
            blocks_kwargs["theme"] = theme_cls()
    if "css" in init_params:
        blocks_kwargs["css"] = LAWRAG_CSS

    header_md = (
        "# Tra cứu & Giải đáp Pháp luật Tiếng Việt\n"
        f"Cấu hình: `{config_label}` &nbsp;·&nbsp; Kho ngữ liệu: `{n_chunks_vi}` điều khoản "
        f"&nbsp;·&nbsp; Truy hồi: `{ret_desc}` &nbsp;·&nbsp; Xếp hạng lại: `{reranker_desc}` "
        f"&nbsp;·&nbsp; Mô hình sinh: `{gen_desc}`"
    )

    with gr.Blocks(**blocks_kwargs) as demo:
        gr.HTML(value=f"<style>{LAWRAG_CSS}</style>")
        gr.Markdown(header_md, elem_classes=["lr-masthead"])

        with gr.Row():
            with gr.Column(scale=5):
                gr.Markdown("PHIẾU TRA CỨU", elem_classes=["lr-section-heading"])
                question_box = gr.Textbox(
                    label="Nội dung câu hỏi pháp lý",
                    placeholder="Nhập câu hỏi hoặc số hiệu văn bản (ví dụ: tiêu chuẩn ngạch Kiểm soát viên ngân hàng theo Thông tư 14/2022/TT-NHNN)...",
                    lines=4,
                )
                top_k_slider = gr.Slider(
                    minimum=1,
                    maximum=10,
                    value=int(pipeline.top_k),
                    step=1,
                    label="Số điều khoản đối chiếu (top-k)",
                )
                with gr.Row():
                    submit_btn = gr.Button("Tra cứu văn bản", variant="primary")
                    clear_btn = gr.Button("Làm mới", variant="secondary")

                gr.Examples(
                    examples=DEMO_EXAMPLES,
                    inputs=[question_box, top_k_slider],
                    label="Câu hỏi đối chiếu tham khảo",
                )

            with gr.Column(scale=7):
                status_out = gr.Markdown(
                    value="Trạng thái: Sẵn sàng tra cứu trên kho văn bản quy phạm pháp luật.",
                    elem_classes=["lr-status-strip"],
                )
                gr.Markdown("NỘI DUNG GIẢI ĐÁP", elem_classes=["lr-section-heading"])
                answer_out = gr.Markdown(
                    value="Nhập câu hỏi pháp lý hoặc chọn một câu hỏi tham khảo ở cột trái rồi nhấn **Tra cứu văn bản**.",
                    elem_classes=["lr-answer-sheet"],
                )
                gr.Markdown("ĐIỀU KHOẢN ĐỐI CHIẾU NGUYÊN VĂN", elem_classes=["lr-section-heading"])
                citations_out = gr.HTML(value=render_citations_html([]))

        def _on_submit(q: str, k: int) -> tuple[str, str, str]:
            return run_demo_query(pipeline, q, top_k=int(k), retrieval_only=retrieval_only)

        def _on_clear() -> tuple[str, int, str, str, str]:
            return (
                "",
                int(pipeline.top_k),
                "Trạng thái: Sẵn sàng tra cứu trên kho văn bản quy phạm pháp luật.",
                "Nhập câu hỏi pháp lý hoặc chọn một câu hỏi tham khảo ở cột trái rồi nhấn **Tra cứu văn bản**.",
                render_citations_html([]),
            )

        submit_btn.click(
            fn=_on_submit,
            inputs=[question_box, top_k_slider],
            outputs=[status_out, answer_out, citations_out],
        )
        question_box.submit(
            fn=_on_submit,
            inputs=[question_box, top_k_slider],
            outputs=[status_out, answer_out, citations_out],
        )
        clear_btn.click(
            fn=_on_clear,
            inputs=[],
            outputs=[question_box, top_k_slider, status_out, answer_out, citations_out],
        )

    return demo


def launch_demo(
    config_path: str | Path = DEFAULT_DEMO_CONFIG,
    artifacts_dir: Path | None = None,
    corpus_dir: Path | None = None,
    retrieval_only: bool = False,
    share: bool = False,
    server_port: int = 7860,
    inline: bool = True,
):
    """Load `RAGPipeline` from `config_path` and launch the Gradio interface."""
    cfg_path = Path(config_path)
    paths = get_paths()
    cdir = corpus_dir
    if cdir is None:
        try:
            cdir = paths.corpus_dir
        except FileNotFoundError:
            cdir = None

    pipe = RAGPipeline.from_config(
        cfg_path,
        artifacts_dir=artifacts_dir or paths.artifacts,
        corpus_dir=cdir,
        load_llm=not retrieval_only,
    )
    demo = build_gradio_blocks(
        pipe,
        config_label=cfg_path.stem,
        retrieval_only=retrieval_only,
    )
    return demo.launch(
        share=share,
        server_port=server_port,
        inline=inline,
        show_error=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Launch LawRAG Gradio Demo")
    ap.add_argument("--config", type=str, default=str(DEFAULT_DEMO_CONFIG))
    ap.add_argument("--artifacts-dir", type=str, default=None)
    ap.add_argument("--corpus-dir", type=str, default=None)
    ap.add_argument("--retrieval-only", action="store_true", help="Skip loading LLM for instant CPU retrieval inspection")
    ap.add_argument("--share", action="store_true", help="Create a public gradio.live link (recommended on Colab)")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()

    launch_demo(
        config_path=args.config,
        artifacts_dir=Path(args.artifacts_dir) if args.artifacts_dir else None,
        corpus_dir=Path(args.corpus_dir) if args.corpus_dir else None,
        retrieval_only=args.retrieval_only,
        share=args.share,
        server_port=args.port,
        inline=False,
    )


if __name__ == "__main__":
    main()
