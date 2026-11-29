"""Generate Vietnamese-formatted LaTeX booktabs tables and ablation figures from `results/*_summary.json`.

Follows AGENTS.md Rule 4:
- Vietnamese decimal commas (`0,3478`, `351,0`) and dot thousand separators (`16.439`).
- Automatically bolds the best value per metric column among completed rows.
- Gracefully renders `--` for experiments whose GPU runs have not been synced yet, so `main.tex`
  always compiles cleanly at every stage of the project.

Usage:
    python scripts/make_tables.py [--results-dir results] [--tables-dir report/tables] [--figures-dir report/figures]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from lawrag.config import PROJECT_ROOT, get_paths

RETRIEVAL_EXPS: list[tuple[str, str, str]] = [
    ("E0_baseline", "E0", "2.000 ký tự, chữ thường + \\texttt{vietnamese-sbert} (L2)"),
    ("E1_legal_chunk", "E1", "Chia theo Điều/Khoản (200 từ) + tiêu đề + \\texttt{vietnamese-sbert} (L2)"),
    ("E2a_bkai_biencoder", "E2a", "Chia theo Điều/Khoản + \\texttt{vietnamese-bi-encoder} (\\texttt{pyvi}, IP)"),
    ("E3a_bm25_only", "E3a", "Chia theo Điều/Khoản + BM25 (\\texttt{bm25s} + \\texttt{pyvi})"),
    ("E3_hybrid_rrf", "E3", "Kết hợp BM25 + \\texttt{vietnamese-bi-encoder} qua RRF"),
    ("E4_hybrid_rerank", "E4", "E3 + Cross-Encoder \\texttt{bge-reranker-v2-m3} (top-50)"),
    ("E5_doc_boost", "E5", "E4 + ưu tiên số hiệu và tên luật (đối chiếu năm)"),
]

GENERATION_EXPS: list[tuple[str, str, str]] = [
    ("E0_baseline", "E0", "Baseline gốc (\\texttt{Qwen1.5-1.8B}, lẫn \\emph{prompt}, 256 token)"),
    ("E0b_baseline_clean_output", "E0b", "Baseline tách bỏ \\emph{prompt} lặp lại (256 token)"),
    ("E5b_best_retrieval_base_llm", "E5b", "Truy hồi E5 + \\texttt{Qwen1.5-1.8B} (tách \\emph{prompt}, 256 token)"),
    ("E6_instruct_llm", "E6", "Truy hồi E5 + \\texttt{Qwen2.5-3B-Instruct} (\\emph{chat template}, 256 token)"),
    ("E7_legal_prompt", "E7", "E6 + \\emph{prompt} pháp lý ``Căn cứ theo\\dots{}''"),
    ("E8_max_tokens", "E8", "E7 + mở rộng \\texttt{max\\_new\\_tokens = 768}"),
    ("E9_context_integration", "E9", "E8 + gộp nhãn nguồn, khử trùng và đảo thứ tự ngữ cảnh"),
]


def fmt_vi_float(val: float | None, decimals: int = 4, bold: bool = False) -> str:
    """Format a float with Vietnamese dot thousand separators and decimal comma (`0,3478`, `2.386,7`)."""
    if val is None:
        return "--"
    raw = f"{val:,.{decimals}f}"
    s = raw.replace(",", "_").replace(".", ",").replace("_", ".")
    return f"\\textbf{{{s}}}" if bold else s


def fmt_vi_int(val: int) -> str:
    """Format an integer with Vietnamese dot thousand separators (`16.439`)."""
    return f"{int(val):,}".replace(",", ".")


def _load_json_summary(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data.get("summary", data)
    except (ValueError, OSError):
        return None


def _best_value(rows: list[dict | None], key: str) -> float | None:
    vals = [float(r[key]) for r in rows if r is not None and key in r and r[key] is not None]
    return max(vals) if len(vals) >= 2 else None


def build_retrieval_table(results_dir: Path, split: str = "covered") -> str:
    """Build LaTeX `booktabs` table for E0..E5 retrieval ablation."""
    summaries = [_load_json_summary(results_dir / f"{exp_id}_{split}_retrieval_summary.json") for exp_id, _, _ in RETRIEVAL_EXPS]
    metrics = ("Hit@1", "Hit@5", "Hit@10", "MRR@10")
    bests = {m: _best_value(summaries, m) for m in metrics}

    lines = [
        "% Bảng sinh tự động bởi scripts/make_tables.py — không sửa tay",
        "\\begin{table}[H]",
        "\\centering",
        "\\caption{Kết quả đánh giá tầng truy hồi trên tập \\texttt{covered} (69 câu hỏi có văn bản đích trong kho, không thuộc \\texttt{test}). Hạng \\(k\\) tính theo văn bản duy nhất.}",
        "\\label{tab:retrieval_ablation}",
        "\\small",
        "\\setlength{\\tabcolsep}{4.5pt}",
        "\\begin{tabularx}{\\textwidth}{l>{\\raggedright\\arraybackslash}Xrrrrr}",
        "\\toprule",
        "\\textbf{Mã} & \\textbf{Cấu hình truy hồi} & \\textbf{Hit@1} & \\textbf{Hit@5} & \\textbf{Hit@10} & \\textbf{MRR@10} & \\textbf{TG (s)} \\\\",
        "\\midrule",
    ]
    for (_exp_id, label, desc), row in zip(RETRIEVAL_EXPS, summaries):
        cells = []
        for m in metrics:
            v = float(row[m]) if (row is not None and m in row) else None
            is_best = v is not None and bests[m] is not None and abs(v - bests[m]) < 1e-9
            cells.append(fmt_vi_float(v, decimals=4, bold=is_best))
        elapsed = fmt_vi_float(float(row["elapsed_sec"]), decimals=2) if (row is not None and "elapsed_sec" in row) else "--"
        lines.append(f"{label} & {desc} & {' & '.join(cells)} & {elapsed} \\\\")

    lines += [
        "\\bottomrule",
        "\\end{tabularx}",
        "\\end{table}",
        "",
    ]
    return "\n".join(lines)


def build_generation_table(results_dir: Path, split: str = "dev") -> str:
    """Build LaTeX `booktabs` table for E0..E9 End-to-End QA ablation."""
    summaries = [_load_json_summary(results_dir / f"{exp_id}_{split}_summary.json") for exp_id, _, _ in GENERATION_EXPS]
    metrics = ("Cosine_Similarity", "Jaccard_Similarity", "Token_Overlap", "BLEU_Score", "ROUGE_L")
    bests = {m: _best_value(summaries, m) for m in metrics}
    n_q = 100 if split == "dev" else 69
    caption_split = f"\\texttt{{{split}}} ({fmt_vi_int(n_q)} câu)"

    lines = [
        "% Bảng sinh tự động bởi scripts/make_tables.py — không sửa tay",
        "\\begin{table}[H]",
        "\\centering",
        f"\\caption{{Kết quả đánh giá câu trả lời đầu-cuối trên tập {caption_split}. Độ đo Cosine tính cố định bằng \\texttt{{keepitreal/vietnamese-sbert}}.}}",
        f"\\label{{tab:generation_ablation_{split}}}",
        "\\small",
        "\\setlength{\\tabcolsep}{4pt}",
        "\\begin{tabularx}{\\textwidth}{l>{\\raggedright\\arraybackslash}Xrrrrrr}",
        "\\toprule",
        "\\textbf{Mã} & \\textbf{Cấu hình hệ thống} & \\textbf{Cosine} & \\textbf{Jaccard} & \\textbf{Overlap} & \\textbf{BLEU} & \\textbf{ROUGE-L} & \\textbf{Từ TB} \\\\",
        "\\midrule",
    ]
    for (_exp_id, label, desc), row in zip(GENERATION_EXPS, summaries):
        cells = []
        for m in metrics:
            v = float(row[m]) if (row is not None and m in row) else None
            is_best = v is not None and bests[m] is not None and abs(v - bests[m]) < 1e-9
            cells.append(fmt_vi_float(v, decimals=4, bold=is_best))
        avg_w = fmt_vi_float(float(row["avg_pred_words"]), decimals=1) if (row is not None and "avg_pred_words" in row) else "--"
        lines.append(f"{label} & {desc} & {' & '.join(cells)} & {avg_w} \\\\")
        if label in ("E0b", "E5b"):
            lines.append("\\midrule")

    lines += [
        "\\bottomrule",
        "\\end{tabularx}",
        "\\end{table}",
        "",
    ]
    return "\n".join(lines)


def _render_test_panel_rows(
    candidates: list[tuple[str, str]],
    summaries: list[dict | None],
    metrics: tuple[str, ...],
) -> list[str]:
    bests = {m: _best_value(summaries, m) for m in metrics}
    out: list[str] = []
    for (_eid, label), row in zip(candidates, summaries):
        cells = []
        for m in metrics:
            v = float(row[m]) if (row is not None and m in row) else None
            is_best = v is not None and bests[m] is not None and abs(v - bests[m]) < 1e-9
            cells.append(fmt_vi_float(v, decimals=4, bold=is_best))
        avg_w = fmt_vi_float(float(row["avg_pred_words"]), decimals=1) if (row is not None and "avg_pred_words" in row) else "--"
        out.append(f"{label} & {' & '.join(cells)} & {avg_w} \\\\")

    e0_row, e0b_row, best_row = summaries[0], summaries[1], summaries[2]
    if e0_row is not None and best_row is not None:
        out.append("\\midrule")
        deltas = []
        for m in metrics:
            diff = float(best_row[m]) - float(e0_row[m])
            sign = "+" if diff >= 0 else ""
            deltas.append(sign + fmt_vi_float(diff, decimals=4))
        out.append(f"Chênh lệch so với E0 & {' & '.join(deltas)} & -- \\\\")
    if e0b_row is not None and best_row is not None:
        deltas_b = []
        for m in metrics:
            diff = float(best_row[m]) - float(e0b_row[m])
            sign = "+" if diff >= 0 else ""
            deltas_b.append(sign + fmt_vi_float(diff, decimals=4))
        out.append(f"Chênh lệch so với E0b & {' & '.join(deltas_b)} & -- \\\\")
    return out


def build_final_test_table(results_dir: Path, best_exp_id: str = "E8_max_tokens") -> str:
    """Build LaTeX `booktabs` table comparing Baseline (E0, E0b) vs Best System on frozen `test` (200) & `covered_test` (6)."""
    short_best = best_exp_id.split("_")[0]
    candidates = [
        ("E0_baseline", "E0 (Baseline gốc)"),
        ("E0b_baseline_clean_output", "E0b (Baseline tách \\emph{prompt})"),
        (best_exp_id, f"Hệ thống đề xuất ({short_best})"),
    ]
    metrics = ("Cosine_Similarity", "Jaccard_Similarity", "Token_Overlap", "BLEU_Score", "ROUGE_L")
    test_summaries = [_load_json_summary(results_dir / f"{eid}_test_summary.json") for eid, _ in candidates]
    cov_test_summaries = [_load_json_summary(results_dir / f"{eid}_covered_test_summary.json") for eid, _ in candidates]

    lines = [
        "% Bảng sinh tự động bởi scripts/make_tables.py — không sửa tay",
        "\\begin{table}[H]",
        "\\centering",
        "\\caption{Kết quả đánh giá trên tập kiểm thử đóng băng \\texttt{test} (200 câu) và tập con có văn bản đích trong kho \\texttt{covered\\_test} (6 câu).}",
        "\\label{tab:final_test}",
        "\\small",
        "\\setlength{\\tabcolsep}{4pt}",
        "\\begin{tabularx}{\\textwidth}{>{\\raggedright\\arraybackslash}Xrrrrrr}",
        "\\toprule",
        "\\textbf{Hệ thống} & \\textbf{Cosine} & \\textbf{Jaccard} & \\textbf{Overlap} & \\textbf{BLEU} & \\textbf{ROUGE-L} & \\textbf{Từ TB} \\\\",
        "\\midrule",
        "\\multicolumn{7}{l}{\\emph{Phần A: Toàn bộ tập kiểm thử \\texttt{test} (200 câu hỏi, độ phủ kho 3,03\\%)}} \\\\",
        "\\midrule",
    ]
    lines += _render_test_panel_rows(candidates, test_summaries, metrics)

    if any(r is not None for r in cov_test_summaries):
        e0_ctx = cov_test_summaries[0].get("ctx_Hit@5") if cov_test_summaries[0] else None
        best_ctx = cov_test_summaries[2].get("ctx_Hit@5") if cov_test_summaries[2] else None
        ctx_note = ""
        if e0_ctx is not None and best_ctx is not None:
            ctx_note = f"; \\texttt{{ctx\\_Hit@5}}: {fmt_vi_float(e0_ctx * 100, 2)}\\% $\\rightarrow$ {fmt_vi_float(best_ctx * 100, 2)}\\%"
        lines += [
            "\\midrule",
            f"\\multicolumn{{7}}{{l}}{{\\emph{{Phần B: Tập con \\texttt{{covered\\_test}} (6 câu có văn bản trong kho{ctx_note})}}}} \\\\",
            "\\midrule",
        ]
        lines += _render_test_panel_rows(candidates, cov_test_summaries, metrics)

    lines += [
        "\\bottomrule",
        "\\end{tabularx}",
        "\\end{table}",
        "",
    ]
    return "\n".join(lines)


def maybe_plot_ablation_figure(results_dir: Path, figures_dir: Path) -> Path | None:
    """Plot retrieval (`covered`) and generation (`dev`) progression if >= 2 results exist."""
    ret_rows = [
        (label, _load_json_summary(results_dir / f"{eid}_covered_retrieval_summary.json"))
        for eid, label, _ in RETRIEVAL_EXPS
    ]
    ret_avail = [(lbl, r) for lbl, r in ret_rows if r is not None]

    gen_rows = [
        (label, _load_json_summary(results_dir / f"{eid}_dev_summary.json"))
        for eid, label, _ in GENERATION_EXPS
    ]
    gen_avail = [(lbl, r) for lbl, r in gen_rows if r is not None]

    if len(ret_avail) < 2 and len(gen_avail) < 2:
        return None

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures_dir.mkdir(parents=True, exist_ok=True)
    out_pdf = figures_dir / "ablation_progression.pdf"

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    if ret_avail:
        xs = [lbl for lbl, _ in ret_avail]
        for m, marker in (("Hit@1", "o"), ("Hit@5", "s"), ("Hit@10", "^"), ("MRR@10", "D")):
            axes[0].plot(xs, [float(r[m]) for _, r in ret_avail], marker=marker, label=m)
        axes[0].set_title("(a) Truy hồi trên tập covered (69 câu)")
        axes[0].set_ylim(0, 1.05)
        axes[0].grid(True, alpha=0.3)
        axes[0].legend(fontsize=8)
    else:
        axes[0].set_visible(False)

    if gen_avail:
        xs = [lbl for lbl, _ in gen_avail]
        for m, lbl_short, marker in (
            ("Cosine_Similarity", "Cosine", "o"),
            ("Jaccard_Similarity", "Jaccard", "s"),
            ("BLEU_Score", "BLEU", "D"),
            ("ROUGE_L", "ROUGE-L", "^"),
        ):
            axes[1].plot(xs, [float(r[m]) for _, r in gen_avail], marker=marker, label=lbl_short)
        axes[1].set_title("(b) Sinh câu trả lời trên tập dev (100 câu)")
        axes[1].set_ylim(0, 0.9)
        axes[1].grid(True, alpha=0.3)
        axes[1].legend(fontsize=8)
    else:
        axes[1].set_visible(False)

    fig.tight_layout()
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    return out_pdf


def generate_all_tables(
    results_dir: Path,
    tables_dir: Path,
    figures_dir: Path | None = None,
    best_exp_id: str = "E8_max_tokens",
) -> list[Path]:
    tables_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    p_ret = tables_dir / "retrieval_ablation.tex"
    p_ret.write_text(build_retrieval_table(results_dir, split="covered"), encoding="utf-8")
    written.append(p_ret)

    p_gen_dev = tables_dir / "generation_ablation.tex"
    p_gen_dev.write_text(build_generation_table(results_dir, split="dev"), encoding="utf-8")
    written.append(p_gen_dev)

    p_gen_cov = tables_dir / "generation_ablation_covered.tex"
    p_gen_cov.write_text(build_generation_table(results_dir, split="covered"), encoding="utf-8")
    written.append(p_gen_cov)

    p_test = tables_dir / "final_test_results.tex"
    p_test.write_text(build_final_test_table(results_dir, best_exp_id=best_exp_id), encoding="utf-8")
    written.append(p_test)

    if figures_dir is not None:
        fig_path = maybe_plot_ablation_figure(results_dir, figures_dir)
        if fig_path is not None:
            written.append(fig_path)
    return written


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", type=str, default=None)
    ap.add_argument("--tables-dir", type=str, default=str(PROJECT_ROOT / "report" / "tables"))
    ap.add_argument("--figures-dir", type=str, default=str(PROJECT_ROOT / "report" / "figures"))
    ap.add_argument("--best-exp-id", type=str, default="E8_max_tokens")
    args = ap.parse_args()

    rdir = Path(args.results_dir) if args.results_dir else get_paths().results
    written = generate_all_tables(
        results_dir=rdir,
        tables_dir=Path(args.tables_dir),
        figures_dir=Path(args.figures_dir),
        best_exp_id=args.best_exp_id,
    )
    for p in written:
        print(f"Wrote {p}")


if __name__ == "__main__":
    main()
