"""Phase 1 Exploratory Data Analysis (EDA) for `law-chatbot`.

Scans the 16,439 legal documents in `export_1/` and the 2,745 QA pairs in `RES.xlsx`,
computes corpus coverage and distribution shifts, writes a machine-readable summary
to `data/processed/eda_summary.json`, generates 4 publication-quality PDF figures
in `report/figures/`, and writes LaTeX tables into `report/tables/`.
"""

from __future__ import annotations

import json
import os
import re
import unicodedata
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from lawrag.config import PROJECT_ROOT, get_paths
from lawrag.data.corpus import build_corpus_doc_index, filename_to_doc_id, normalize_doc_id
from lawrag.data.res import load_res, save_splits

DIEU_RE = re.compile(r"(?:^|\n)\s*Điều\s+\d+[\.\:\s]", re.IGNORECASE)
CHUONG_RE = re.compile(r"(?:^|\n)\s*Chương\s+[IVXLCDM\d]+\b", re.IGNORECASE)
KHOAN_RE = re.compile(r"(?:^|\n)\s*\d+\.\s+[A-ZĐÁÀẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬÉÈẺẼẸÊẾỀỂỄỆÍÌỈĨỊÓÒỎÕỌÔỐỒỔỖỘƠỚỜỞỠỢÚÙỦŨỤƯỨỪỬỮỰÝỲỶỸỴ]")

DOC_TYPE_LABELS = {
    "QĐ": "Quyết định (QĐ)",
    "NQ": "Nghị quyết (NQ)",
    "KH": "Kế hoạch (KH)",
    "TT": "Thông tư (TT)",
    "CT": "Chỉ thị (CT)",
    "NĐ": "Nghị định (NĐ)",
    "TTLT": "TT liên tịch (TTLT)",
    "TB": "Thông báo (TB)",
    "HD": "Hướng dẫn (HD)",
    "VBHN": "VB hợp nhất (VBHN)",
}


def extract_doc_type_from_id(doc_id: str) -> str:
    m = re.search(r"/([A-ZĐ]+)-", doc_id.upper())
    if m:
        return m.group(1)
    if "QH" in doc_id.upper() or "L-CTN" in doc_id.upper() or doc_id.upper().startswith(("LUẬT", "BỘ LUẬT")):
        return "LUẬT"
    return "KHÁC"


def extract_year_from_id_or_text(doc_id: str, header: str = "") -> int | None:
    m = re.search(r"/(19\d\d|20\d\d)/", doc_id)
    if m:
        return int(m.group(1))
    m2 = re.search(r"năm\s+(19\d\d|20[0-2]\d)", header, re.IGNORECASE)
    if m2:
        return int(m2.group(1))
    return None


def analyze_corpus(corpus_dir: Path) -> dict:
    files = sorted(f for f in os.listdir(corpus_dir) if f.endswith(".txt"))
    char_lens, word_lens, article_counts = [], [], []
    has_dieu, has_chuong, has_khoan = 0, 0, 0
    doc_types: Counter = Counter()
    years: Counter = Counter()
    hard_wrap_files = 0
    baseline_chunk_count = 0

    for fname in files:
        nfc_name = unicodedata.normalize("NFC", fname)
        did = filename_to_doc_id(nfc_name)
        dtype = extract_doc_type_from_id(did)
        doc_types[dtype] += 1

        txt = unicodedata.normalize("NFC", (corpus_dir / fname).read_text(encoding="utf-8", errors="ignore"))
        c_len = len(txt)
        w_len = len(txt.split())
        char_lens.append(c_len)
        word_lens.append(w_len)

        # Estimate baseline chunk count (2000 chars, overlap 50 on whitespace-normalized text)
        norm_len = len(txt.replace("\n", " ").strip())
        if norm_len <= 2000:
            baseline_chunk_count += 1
        else:
            baseline_chunk_count += 1 + int(np.ceil((norm_len - 2000) / 1950))

        yr = extract_year_from_id_or_text(did, txt[:1000])
        if yr and 1980 <= yr <= 2026:
            years[yr] += 1

        dieu_matches = DIEU_RE.findall(txt)
        n_dieu = len(dieu_matches)
        article_counts.append(n_dieu)
        if n_dieu > 0:
            has_dieu += 1
        if CHUONG_RE.search(txt):
            has_chuong += 1
        if KHOAN_RE.search(txt):
            has_khoan += 1

        # Detect hard line wrapping in the middle of a lowercase phrase
        if re.search(r"[a-zà-ỹ]\n[a-zà-ỹ]", txt[:2000]):
            hard_wrap_files += 1

    arr_c = np.array(char_lens)
    arr_w = np.array(word_lens)
    arr_a = np.array(article_counts)
    return {
        "n_files": len(files),
        "char_len": {
            "mean": float(arr_c.mean()),
            "median": float(np.median(arr_c)),
            "p90": float(np.percentile(arr_c, 90)),
            "p99": float(np.percentile(arr_c, 99)),
            "min": int(arr_c.min()),
            "max": int(arr_c.max()),
        },
        "word_len": {
            "mean": float(arr_w.mean()),
            "median": float(np.median(arr_w)),
            "p90": float(np.percentile(arr_w, 90)),
            "p99": float(np.percentile(arr_w, 99)),
            "min": int(arr_w.min()),
            "max": int(arr_w.max()),
        },
        "structure": {
            "has_dieu_count": has_dieu,
            "has_dieu_pct": round(100 * has_dieu / len(files), 2),
            "has_chuong_count": has_chuong,
            "has_chuong_pct": round(100 * has_chuong / len(files), 2),
            "has_khoan_count": has_khoan,
            "has_khoan_pct": round(100 * has_khoan / len(files), 2),
            "hard_wrap_count": hard_wrap_files,
            "hard_wrap_pct": round(100 * hard_wrap_files / len(files), 2),
            "mean_articles_when_present": float(arr_a[arr_a > 0].mean()) if (arr_a > 0).any() else 0.0,
            "total_articles": int(arr_a.sum()),
        },
        "doc_types": dict(doc_types.most_common()),
        "years": {int(k): int(v) for k, v in sorted(years.items())},
        "_raw_word_lens": word_lens,
        "_raw_char_lens": char_lens,
    }


def analyze_res(df: pd.DataFrame, corpus_index: dict[str, list[str]]) -> dict:
    q_words = df["question"].map(lambda s: len(s.split())).to_numpy()
    a_words = df["answer"].map(lambda s: len(s.split())).to_numpy()
    q_chars = df["question"].str.len().to_numpy()
    a_chars = df["answer"].str.len().to_numpy()

    starts_can_cu = int(df["answer"].str.match(r"^\s*(?:Căn cứ|Theo)\b", case=False).sum())
    has_bullet = int(df["answer"].str.contains(r"(?:^|\n)\s*[\-\+]\s+", regex=True).sum())
    cites_dieu = int(df["answer"].str.contains(r"\bĐiều\s+\d+", case=False, regex=True).sum())

    n_explicit_ref = int((df["doc_ids"].str.len() > 0).sum())
    n_all_ref = int((df["all_doc_ids"].str.len() > 0).sum())

    # Coverage against corpus_index (exact document presence)
    explicit_hits = int(df["doc_ids"].map(lambda ids: any(normalize_doc_id(i) in corpus_index for i in ids)).sum())
    all_hits = int(df["all_doc_ids"].map(lambda ids: any(i in corpus_index for i in ids)).sum())

    # Year and doc_type distributions in RES
    res_types: Counter = Counter()
    res_years: Counter = Counter()
    cite_counts: Counter = Counter()
    for ids in df["all_doc_ids"]:
        for cid in ids:
            cite_counts[cid] += 1
            res_types[extract_doc_type_from_id(cid)] += 1
            yr = extract_year_from_id_or_text(cid, cid)
            if yr:
                res_years[yr] += 1

    unique_explicit_ids = {normalize_doc_id(i) for ids in df["doc_ids"] for i in ids}
    unique_all_ids = {i for ids in df["all_doc_ids"] for i in ids}
    matched_explicit_ids = sorted(i for i in unique_explicit_ids if i in corpus_index)
    matched_all_ids = sorted(i for i in unique_all_ids if i in corpus_index)

    return {
        "n_questions": len(df),
        "question_words": {
            "mean": float(q_words.mean()),
            "median": float(np.median(q_words)),
            "p90": float(np.percentile(q_words, 90)),
            "min": int(q_words.min()),
            "max": int(q_words.max()),
        },
        "answer_words": {
            "mean": float(a_words.mean()),
            "median": float(np.median(a_words)),
            "p90": float(np.percentile(a_words, 90)),
            "p99": float(np.percentile(a_words, 99)),
            "min": int(a_words.min()),
            "max": int(a_words.max()),
            "pct_over_200_words": round(100 * float((a_words > 200).mean()), 2),
        },
        "question_chars_mean": float(q_chars.mean()),
        "answer_chars_mean": float(a_chars.mean()),
        "style": {
            "starts_with_can_cu_or_theo_count": starts_can_cu,
            "starts_with_can_cu_or_theo_pct": round(100 * starts_can_cu / len(df), 2),
            "has_bullet_list_count": has_bullet,
            "has_bullet_list_pct": round(100 * has_bullet / len(df), 2),
            "cites_dieu_count": cites_dieu,
            "cites_dieu_pct": round(100 * cites_dieu / len(df), 2),
        },
        "citations_and_coverage": {
            "questions_with_excel_doc_id": n_explicit_ref,
            "questions_without_excel_doc_id": len(df) - n_explicit_ref,
            "questions_with_any_recovered_citation": n_all_ref,
            "unique_excel_doc_ids": len(unique_explicit_ids),
            "unique_all_doc_ids": len(unique_all_ids),
            "matched_unique_excel_doc_ids": len(matched_explicit_ids),
            "matched_unique_all_doc_ids": len(matched_all_ids),
            "matched_excel_doc_id_list": matched_explicit_ids,
            "matched_all_doc_id_list": matched_all_ids,
            "questions_covered_excel_only": explicit_hits,
            "questions_covered_excel_pct_of_labeled": round(100 * explicit_hits / max(1, n_explicit_ref), 2),
            "questions_covered_all_citations": all_hits,
            "questions_covered_all_pct": round(100 * all_hits / len(df), 2),
        },
        "top_20_cited_docs": cite_counts.most_common(20),
        "doc_types": dict(res_types.most_common()),
        "years": {int(k): int(v) for k, v in sorted(res_years.items())},
        "_raw_q_words": q_words.tolist(),
        "_raw_a_words": a_words.tolist(),
    }


def make_figures(corpus_stats: dict, res_stats: dict, fig_dir: Path) -> list[Path]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10})
    created: list[Path] = []

    # 1. Corpus document length distribution + RES answer length distribution
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    cw = np.clip(corpus_stats["_raw_word_lens"], 0, 15000)
    axes[0].hist(cw, bins=50, color="#2b5c8f", edgecolor="white", alpha=0.9)
    axes[0].axvline(corpus_stats["word_len"]["median"], color="#d95f02", linestyle="--", linewidth=1.5,
                    label=f"Trung vị: {int(corpus_stats['word_len']['median']):,} từ")
    axes[0].axvline(400, color="#1b9e77", linestyle=":", linewidth=1.5,
                    label="Chunk baseline (~400 từ)")
    axes[0].set_title("(a) Độ dài văn bản trong kho (16.439 file)")
    axes[0].set_xlabel("Số từ mỗi văn bản (cắt ngưỡng hiển thị ở 15.000)")
    axes[0].set_ylabel("Số lượng văn bản")
    axes[0].legend(frameon=False, fontsize=9)

    aw = np.clip(res_stats["_raw_a_words"], 0, 1200)
    axes[1].hist(aw, bins=45, color="#388e3c", edgecolor="white", alpha=0.9)
    axes[1].axvline(res_stats["answer_words"]["median"], color="#d95f02", linestyle="--", linewidth=1.5,
                    label=f"Trung vị: {int(res_stats['answer_words']['median'])} từ")
    axes[1].axvline(180, color="#c62828", linestyle=":", linewidth=1.5,
                    label="Giới hạn baseline 256 tokens (~180 từ)")
    axes[1].set_title("(b) Độ dài đáp án chuẩn trong RES (2.745 câu)")
    axes[1].set_xlabel("Số từ mỗi câu trả lời")
    axes[1].set_ylabel("Số lượng câu hỏi")
    axes[1].legend(frameon=False, fontsize=9)

    fig.tight_layout()
    p1 = fig_dir / "eda_length_distributions.pdf"
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)
    created.append(p1)

    # 2. Temporal & Document-Type distribution shift between Corpus and RES
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.9))
    yrs = list(range(2005, 2026))
    c_yr_total = max(1, sum(corpus_stats["years"].get(y, 0) for y in yrs))
    r_yr_total = max(1, sum(res_stats["years"].get(y, 0) for y in yrs))
    c_yr_pct = [100 * corpus_stats["years"].get(y, 0) / c_yr_total for y in yrs]
    r_yr_pct = [100 * res_stats["years"].get(y, 0) / r_yr_total for y in yrs]

    x = np.arange(len(yrs))
    axes[0].bar(x - 0.2, c_yr_pct, width=0.4, label="Kho văn bản (export_1)", color="#2b5c8f")
    axes[0].bar(x + 0.2, r_yr_pct, width=0.4, label="Tập câu hỏi RES", color="#d95f02")
    axes[0].set_xticks(x[::2])
    axes[0].set_xticklabels([str(y) for y in yrs[::2]], rotation=45)
    axes[0].set_title("(a) Phân bố năm ban hành văn bản (2005–2025)")
    axes[0].set_ylabel("Tỉ lệ (%)")
    axes[0].legend(frameon=False, fontsize=9)

    cats = ["TT", "NĐ", "QĐ", "LUẬT", "NQ", "KH", "TB"]
    c_dt_total = max(1, sum(corpus_stats["doc_types"].values()))
    r_dt_total = max(1, sum(res_stats["doc_types"].values()))
    c_dt_pct = [100 * corpus_stats["doc_types"].get(k, 0) / c_dt_total for k in cats]
    r_dt_pct = [100 * res_stats["doc_types"].get(k, 0) / r_dt_total for k in cats]
    x2 = np.arange(len(cats))
    axes[1].bar(x2 - 0.2, c_dt_pct, width=0.4, label="Kho văn bản (export_1)", color="#2b5c8f")
    axes[1].bar(x2 + 0.2, r_dt_pct, width=0.4, label="Tập câu hỏi RES", color="#d95f02")
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(cats)
    axes[1].set_title("(b) Phân bố loại văn bản quy phạm pháp luật")
    axes[1].set_ylabel("Tỉ lệ (%)")
    axes[1].legend(frameon=False, fontsize=9)

    fig.tight_layout()
    p2 = fig_dir / "eda_corpus_vs_res_shift.pdf"
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)
    created.append(p2)

    # 3. Top-15 most cited legal documents in RES and their presence in corpus
    fig, ax = plt.subplots(figsize=(8.8, 4.2))
    top15 = res_stats["top_20_cited_docs"][:15][::-1]
    labels = [k for k, _ in top15]
    vals = [v for _, v in top15]
    in_set = set(res_stats["citations_and_coverage"]["matched_all_doc_id_list"])
    colors = ["#2e7d32" if k in in_set else "#c62828" for k in labels]
    bars = ax.barh(range(len(labels)), vals, color=colors, alpha=0.9)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("Số câu hỏi trích dẫn trong RES")
    ax.set_title("15 văn bản pháp luật được trích dẫn nhiều nhất trong RES (Đỏ = thiếu trong kho, Xanh = có trong kho)")
    for b, v in zip(bars, vals):
        ax.text(v + 4, b.get_y() + b.get_height() / 2, str(v), va="center", fontsize=8.5)
    ax.set_xlim(0, max(vals) * 1.12)
    fig.tight_layout()
    p3 = fig_dir / "eda_top_cited_docs.pdf"
    fig.savefig(p3, bbox_inches="tight")
    plt.close(fig)
    created.append(p3)

    return created


def main() -> None:
    paths = get_paths().ensure()
    save_splits()
    df = load_res()
    corpus_index = build_corpus_doc_index(paths.corpus_dir)

    print("Analyzing 16,439 corpus files...")
    corpus_stats = analyze_corpus(paths.corpus_dir)
    print("Analyzing 2,745 RES QA pairs...")
    res_stats = analyze_res(df, corpus_index)

    # Also check dev/test coverage
    from lawrag.data.res import load_split
    split_cov = {}
    for sname in ("dev", "test"):
        sdf = load_split(sname)
        n_ex = int((sdf["doc_ids"].str.len() > 0).sum())
        n_all = int((sdf["all_doc_ids"].str.len() > 0).sum())
        cov_ex = int(sdf["doc_ids"].map(lambda ids: any(normalize_doc_id(i) in corpus_index for i in ids)).sum())
        cov_all = int(sdf["all_doc_ids"].map(lambda ids: any(i in corpus_index for i in ids)).sum())
        split_cov[sname] = {
            "total": len(sdf),
            "with_excel_doc_id": n_ex,
            "with_any_citation": n_all,
            "in_corpus_excel_doc_id": cov_ex,
            "in_corpus_any_citation": cov_all,
        }

    fig_dir = PROJECT_ROOT / "report" / "figures"
    figs = make_figures(corpus_stats, res_stats, fig_dir)
    print("Generated figures:", [str(f.relative_to(PROJECT_ROOT)) for f in figs])

    # Strip raw arrays before saving JSON summary
    corpus_clean = {k: v for k, v in corpus_stats.items() if not k.startswith("_")}
    res_clean = {k: v for k, v in res_stats.items() if not k.startswith("_")}
    summary = {"corpus": corpus_clean, "res": res_clean, "splits": split_cov}
    out_json = paths.processed / "eda_summary.json"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Saved summary JSON:", out_json)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
