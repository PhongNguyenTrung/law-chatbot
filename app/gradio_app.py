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
/* VOICE  work: a reference desk for legal staff, plain and exact
   IDEA   a ruled register of legal grounds, like a lawyer's citation sheet
   PICTURE the citation register: one ruled row per retrieved clause, verbatim text inside
   COLOUR stone ground, white panels, black ink, brick for what matters (marks, focus, slider)
   TYPE   Be Vietnam Pro throughout (built for Vietnamese diacritics), weight contrast 400/600/700
   LAYOUT laptop: title left + system facts right, then question (5) | answer + register (7);
          phone: title, facts, question, answer, register stacked */
@import url('https://fonts.googleapis.com/css2?family=Be+Vietnam+Pro:wght@400;500;600;700&display=swap');

:root {
  --lr-bg: #e7e4df;
  --lr-panel: #ffffff;
  --lr-ink: #161514;
  --lr-ink-2: #55514c;
  --lr-rule: #cdc8c0;
  --lr-brick: #c8371e;
  --lr-mark: rgba(200, 55, 30, 0.14);
  --lr-on-ink: #ffffff;
  --lr-hover: #f4f2ee;
}

.dark {
  --lr-bg: #171513;
  --lr-panel: #211f1c;
  --lr-ink: #ece8e2;
  --lr-ink-2: #aaa49b;
  --lr-rule: #3a3632;
  --lr-brick: #ea6a4c;
  --lr-mark: rgba(234, 106, 76, 0.24);
  --lr-on-ink: #171513;
  --lr-hover: #2a2723;
}

body, gradio-app {
  background: var(--lr-bg) !important;
}

.gradio-container {
  max-width: 1240px !important;
  background: var(--lr-bg) !important;
  color: var(--lr-ink);
  font-family: 'Be Vietnam Pro', -apple-system, 'Segoe UI', sans-serif !important;
  --font: 'Be Vietnam Pro', -apple-system, 'Segoe UI', sans-serif;
  --body-background-fill: var(--lr-bg);
  --body-text-color: var(--lr-ink);
  --body-text-color-subdued: var(--lr-ink-2);
  --background-fill-primary: var(--lr-panel);
  --background-fill-secondary: var(--lr-bg);
  --block-background-fill: var(--lr-panel);
  --block-border-color: var(--lr-rule);
  --block-border-width: 1px;
  --block-radius: 4px;
  --block-shadow: none;
  --block-label-background-fill: transparent;
  --block-label-text-color: var(--lr-ink-2);
  --block-label-border-width: 0px;
  --block-title-text-color: var(--lr-ink);
  --block-info-text-color: var(--lr-ink-2);
  --border-color-primary: var(--lr-rule);
  --border-color-accent: var(--lr-brick);
  --input-background-fill: var(--lr-panel);
  --input-border-color: var(--lr-rule);
  --input-border-color-focus: var(--lr-ink);
  --input-radius: 4px;
  --input-shadow: none;
  --input-shadow-focus: 0 0 0 2px var(--lr-mark);
  --input-text-size: 16px;
  --button-primary-background-fill: var(--lr-ink);
  --button-primary-background-fill-hover: var(--lr-brick);
  --button-primary-text-color: var(--lr-on-ink);
  --button-primary-text-color-hover: #ffffff;
  --button-primary-border-color: var(--lr-ink);
  --button-primary-border-color-hover: var(--lr-brick);
  --button-secondary-background-fill: transparent;
  --button-secondary-background-fill-hover: var(--lr-hover);
  --button-secondary-text-color: var(--lr-ink);
  --button-secondary-border-color: var(--lr-rule);
  --button-shadow: none;
  --button-shadow-hover: none;
  --button-large-radius: 4px;
  --button-small-radius: 4px;
  --color-accent: var(--lr-brick);
  --color-accent-soft: var(--lr-mark);
  --slider-color: var(--lr-brick);
  --link-text-color: var(--lr-brick);
  --table-border-color: var(--lr-rule);
  --table-even-background-fill: var(--lr-panel);
  --table-odd-background-fill: var(--lr-panel);
  --table-row-focus: var(--lr-hover);
}

.lr-masthead {
  padding: 8px 0 4px 0;
}

.lr-masthead h1 {
  font-size: clamp(30px, 4vw, 44px) !important;
  font-weight: 700 !important;
  line-height: 1.05 !important;
  letter-spacing: -0.02em;
  color: var(--lr-ink) !important;
  margin: 0 0 10px 0 !important;
}

.lr-masthead p {
  font-size: 16px !important;
  color: var(--lr-ink-2) !important;
  max-width: 52ch;
  margin: 0 !important;
}

.lr-system {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(9.5em, 1fr));
  border-top: 2px solid var(--lr-ink);
  border-bottom: 1px solid var(--lr-rule);
}

.lr-system > div {
  padding: 10px 14px 10px 0;
  min-width: 0;
}

.lr-k {
  display: block;
  font-size: 13px;
  color: var(--lr-ink-2);
  margin-bottom: 2px;
}

.lr-v {
  display: block;
  font-size: 15px;
  font-weight: 600;
  color: var(--lr-ink);
  overflow-wrap: anywhere;
  font-variant-numeric: tabular-nums;
}

.lr-v small {
  display: block;
  font-size: 13px;
  font-weight: 400;
  color: var(--lr-ink-2);
}

.lr-heading h2, .lr-heading p {
  font-size: 19px !important;
  font-weight: 700 !important;
  letter-spacing: -0.01em;
  color: var(--lr-ink) !important;
  margin: 18px 0 8px 0 !important;
}

.lr-status {
  display: grid;
  grid-template-columns: max-content max-content minmax(0, 1fr);
  gap: 4px 28px;
  padding: 10px 0;
  border-bottom: 1px solid var(--lr-rule);
}

.lr-status-note {
  display: block;
  font-size: 15px;
  color: var(--lr-ink-2);
}

.lr-doc-ref {
  white-space: nowrap;
}

.lr-answer {
  background: var(--lr-panel);
  border: 1px solid var(--lr-rule);
  border-radius: 4px;
  padding: 18px 22px !important;
  min-height: 140px;
}

.lr-answer, .lr-answer p, .lr-answer li {
  font-size: 16.5px !important;
  line-height: 1.7 !important;
  color: var(--lr-ink) !important;
}

.lr-empty {
  padding: 16px 0;
  border-top: 2px solid var(--lr-ink);
  color: var(--lr-ink-2);
  font-size: 15px;
}

.lr-cites {
  border-top: 2px solid var(--lr-ink);
}

.lr-cites-head, details.lr-cite > summary {
  display: grid;
  grid-template-columns: 2.4em minmax(0, 1fr) max-content;
  gap: 12px;
  align-items: baseline;
}

.lr-cites-head {
  padding: 8px 4px;
  font-size: 13px;
  color: var(--lr-ink-2);
  border-bottom: 1px solid var(--lr-ink);
}

.lr-cites-head span:last-child {
  text-align: right;
}

details.lr-cite {
  border-bottom: 1px solid var(--lr-rule);
}

details.lr-cite > summary {
  cursor: pointer;
  list-style: none;
  padding: 12px 4px;
  color: var(--lr-ink);
}

details.lr-cite > summary::-webkit-details-marker {
  display: none;
}

details.lr-cite > summary:hover {
  background: var(--lr-hover);
}

details.lr-cite > summary:focus-visible {
  outline: 2px solid var(--lr-brick);
  outline-offset: -2px;
}

.lr-rank {
  font-size: 15px;
  font-weight: 600;
  color: var(--lr-ink-2);
  font-variant-numeric: tabular-nums;
}

details.lr-cite[open] .lr-rank {
  color: var(--lr-brick);
}

.lr-docid {
  font-size: 16px;
  font-weight: 700;
  margin-right: 10px;
  white-space: nowrap;
}

.lr-where {
  font-size: 15px;
  color: var(--lr-ink-2);
}

.lr-score {
  font-size: 14px;
  color: var(--lr-ink-2);
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
}

.lr-score::after {
  content: "";
  display: inline-block;
  width: 6px;
  height: 6px;
  margin: 0 2px 2px 12px;
  border-right: 1.5px solid currentColor;
  border-bottom: 1.5px solid currentColor;
  transform: rotate(45deg);
}

details.lr-cite[open] .lr-score::after {
  transform: rotate(-135deg);
  margin-bottom: -1px;
}

.lr-cite-body {
  padding: 2px 4px 18px calc(2.4em + 16px);
}

.lr-cite-src {
  font-size: 13px;
  color: var(--lr-ink-2);
  margin-bottom: 8px;
  overflow-wrap: anywhere;
}

.lr-cite-text {
  font-size: 16px;
  line-height: 1.7;
  color: var(--lr-ink);
  max-width: 72ch;
}

mark.lr-mark {
  background: var(--lr-mark);
  color: inherit;
  padding: 0 1px;
  border-radius: 2px;
}

@media (max-width: 640px) {
  .lr-status {
    grid-template-columns: minmax(0, 1fr);
  }
  .lr-cite-body {
    padding-left: 4px;
  }
  .lr-answer {
    padding: 14px 16px !important;
  }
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


MODE_FULL = "Truy hồi và sinh câu trả lời"
MODE_RETRIEVAL_ONLY = "Chỉ truy hồi, không nạp LLM"
READY_STATUS = "Sẵn sàng. Chưa có lượt tra cứu nào."
READY_ANSWER = "Nhập câu hỏi ở cột trái hoặc chọn một câu hỏi mẫu, rồi nhấn **Tra cứu**."

_RETRIEVAL_LABELS = {
    "bm25": "BM25",
    "dense": "Vector (bi-encoder)",
    "hybrid": "BM25 kết hợp vector",
    "hybrid_rerank": "BM25 kết hợp vector",
}


def _fact(label: str, value_html: str, extra_class: str = "") -> str:
    cls = f' class="{extra_class}"' if extra_class else ""
    return f'<div{cls}><span class="lr-k">{label}</span><span class="lr-v">{value_html}</span></div>'


def status_note_html(text: str) -> str:
    """A one-sentence status line used before the first query and for input errors."""
    return f'<div class="lr-status-note">{html.escape(text)}</div>'


def format_status_banner(citations: list[CitationItem], latency_sec: float, retrieval_only: bool = False) -> str:
    """Render the per-query strip: mode, latency, and the unique documents that were retrieved."""
    seen_docs: list[str] = []
    for c in citations:
        label = f"{c.doc_id} ({c.year})" if (c.year and str(c.year) not in c.doc_id) else c.doc_id
        if label and label not in seen_docs:
            seen_docs.append(label)
    docs_html = (
        ", ".join(f'<span class="lr-doc-ref">{html.escape(d)}</span>' for d in seen_docs)
        if seen_docs
        else "Không tìm thấy"
    )
    mode = MODE_RETRIEVAL_ONLY if retrieval_only else MODE_FULL
    latency_vi = f"{latency_sec:.2f}".replace(".", ",")
    return (
        '<div class="lr-status">'
        + _fact("Chế độ", mode)
        + _fact("Thời gian", f"{latency_vi} giây")
        + _fact(f"Văn bản đối chiếu ({len(seen_docs)})", docs_html)
        + "</div>"
    )


def render_citations_html(citations: list[CitationItem], query: str = "") -> str:
    """Render retrieved `CitationItem` objects as a ruled register; each row expands to the verbatim clause."""
    if not citations:
        return '<div class="lr-empty">Chưa có đoạn văn bản pháp luật nào được truy hồi.</div>'

    rows: list[str] = []
    for item in citations:
        open_attr = " open" if item.rank <= 2 else ""
        doc_id = html.escape(item.doc_id or "Không rõ số hiệu")
        where_parts: list[str] = []
        if item.section:
            where_parts.append(html.escape(item.section))
        if item.year:
            where_parts.append(f"năm {item.year}")
        where = ", ".join(where_parts)
        where = where[:1].upper() + where[1:]
        score_vi = f"{item.score:.4f}".replace(".", ",")
        rows.append(
            f'<details{open_attr} class="lr-cite">'
            f"<summary>"
            f'<span class="lr-rank">{item.rank}</span>'
            f'<span><span class="lr-docid">{doc_id}</span><span class="lr-where">{where}</span></span>'
            f'<span class="lr-score">{score_vi}</span>'
            f"</summary>"
            f'<div class="lr-cite-body">'
            f'<div class="lr-cite-src">{html.escape(item.header)}</div>'
            f'<div class="lr-cite-text">{highlight_query_terms_html(item.body, query)}</div>'
            f"</div>"
            f"</details>"
        )
    head = '<div class="lr-cites-head"><span>Hạng</span><span>Văn bản và điều khoản</span><span>Điểm</span></div>'
    return f'<div class="lr-cites">{head}{"".join(rows)}</div>'


def render_system_html(
    config_label: str,
    provenance: dict,
    retrieval_only: bool,
    has_generator: bool,
) -> str:
    """Render the configuration facts shown beside the title."""
    method = str(provenance.get("retrieval_method", "hybrid_rerank"))
    ret_desc = _RETRIEVAL_LABELS.get(method, method)
    reranker = provenance.get("reranker_model")
    reranker_html = html.escape(str(reranker)) if reranker else "Không dùng"
    n_chunks = provenance.get("n_chunks", 0)
    n_chunks_vi = f"{int(n_chunks):,}".replace(",", ".") + " đoạn" if n_chunks else "Không rõ"
    if retrieval_only or not has_generator:
        gen_html = "Tắt (--retrieval-only)"
    else:
        gen_model = provenance.get("generator_model") or "LLM"
        gen_html = f"{html.escape(str(gen_model))}<small>dưới 4 tỷ tham số</small>"
    return (
        '<div class="lr-system">'
        + _fact("Cấu hình", html.escape(config_label))
        + _fact("Kho văn bản", n_chunks_vi)
        + _fact("Truy hồi", html.escape(ret_desc))
        + _fact("Xếp hạng lại", reranker_html)
        + _fact("Mô hình sinh", gen_html)
        + "</div>"
    )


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
    """Execute one user query and return `(status_html, answer_markdown, citations_html)`."""
    q = str(question or "").strip()
    if not q:
        return (
            status_note_html("Vui lòng nhập câu hỏi pháp luật hoặc chọn một câu hỏi mẫu."),
            "Chưa có câu hỏi.",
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
            "Bản demo đang chạy với `--retrieval-only` nên không sinh câu trả lời. "
            "Các điều khoản truy hồi được nằm ở mục Căn cứ pháp lý bên dưới."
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
    """Construct the Vietnamese legal reference `Blocks` interface (Gradio 4.x/5.x/6.x)."""
    import gradio as gr

    no_llm = retrieval_only or pipeline.generate_fn is None
    system_html = render_system_html(
        config_label,
        pipeline.provenance,
        retrieval_only=retrieval_only,
        has_generator=pipeline.generate_fn is not None,
    )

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
        "Trả lời câu hỏi dựa trên kho văn bản quy phạm pháp luật, "
        "kèm nguyên văn các điều khoản làm căn cứ."
    )

    with gr.Blocks(**blocks_kwargs) as demo:
        # Gradio 6 moved `css` from Blocks() to launch(); inject it inline so every version gets it.
        gr.HTML(value=f"<style>{LAWRAG_CSS}</style>")

        with gr.Row(equal_height=False):
            with gr.Column(scale=5, min_width=320):
                gr.Markdown(header_md, elem_classes=["lr-masthead"])
            with gr.Column(scale=7, min_width=320):
                gr.HTML(value=system_html)

        with gr.Row(equal_height=False):
            with gr.Column(scale=5, min_width=320):
                gr.Markdown("## Câu hỏi", elem_classes=["lr-heading"])
                question_box = gr.Textbox(
                    label="Nội dung câu hỏi",
                    placeholder="Ví dụ: tiêu chuẩn ngạch Kiểm soát viên ngân hàng theo Thông tư 14/2022/TT-NHNN",
                    lines=4,
                )
                top_k_slider = gr.Slider(
                    minimum=1,
                    maximum=10,
                    value=int(pipeline.top_k),
                    step=1,
                    label="Số điều khoản đưa vào ngữ cảnh",
                )
                with gr.Row():
                    submit_btn = gr.Button("Tra cứu", variant="primary")
                    clear_btn = gr.Button("Xoá", variant="secondary")

                gr.Examples(
                    examples=DEMO_EXAMPLES,
                    inputs=[question_box, top_k_slider],
                    label="Câu hỏi mẫu, soạn từ văn bản có trong kho",
                )

            with gr.Column(scale=7, min_width=320):
                gr.Markdown("## Giải đáp", elem_classes=["lr-heading"])
                status_out = gr.HTML(value=status_note_html(READY_STATUS))
                answer_out = gr.Markdown(
                    value=READY_ANSWER if not no_llm else "Bản demo đang chạy với `--retrieval-only` nên không sinh câu trả lời.",
                    elem_classes=["lr-answer"],
                )
                gr.Markdown("## Căn cứ pháp lý", elem_classes=["lr-heading"])
                citations_out = gr.HTML(value=render_citations_html([]))

        def _on_submit(q: str, k: int) -> tuple[str, str, str]:
            return run_demo_query(pipeline, q, top_k=int(k), retrieval_only=retrieval_only)

        def _on_clear() -> tuple[str, int, str, str, str]:
            return (
                "",
                int(pipeline.top_k),
                status_note_html(READY_STATUS),
                READY_ANSWER,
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
