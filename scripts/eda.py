"""Phase 1 Exploratory Data Analysis (EDA) for `law-chatbot`.

Scans the 16,439 legal documents in `export_1/` and the 2,745 QA pairs in `RES.xlsx`,
computes corpus coverage (raw number lookup vs. verified match, see
`lawrag.data.labels.match_citation`) and distribution shifts, writes a machine-readable
summary to `data/processed/eda_summary.json` and generates 3 PDF figures in `report/figures/`.

Read-only with respect to the evaluation splits: run `scripts/make_splits.py` first. Test
questions are never analysed on their own (AGENTS.md rule 2): the test qids are only used to
exclude them from `design_stats_excluding_test`, the statistics that drive design choices.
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
from lawrag.data.corpus import YEAR_IN_ID_RE, build_corpus_docs_by_id, filename_to_doc_id, load_corpus_docs
from lawrag.data.labels import normalize_doc_id
from lawrag.data.res import load_res, load_split, make_splits, verified_doc_ids

# Article heading: "Điều 5." / "ĐIỀU 5:" at the start of a line. Case-sensitive and the number
# must be followed by "." or ":" so wrapped in-text references ("...tại\nĐiều 5 Nghị định này",
# "...\nđiều 12 của Luật") are not counted as headings.
DIEU_RE = re.compile(r"^[ \t]*(?:Điều|ĐIỀU)[ \t]+\d+[a-zđ]?[ \t]*[.:]", re.MULTILINE)
# Chapter heading at the start of a line, case-sensitive (same reasoning as DIEU_RE).
CHUONG_RE = re.compile(r"^[ \t]*(?:Chương|CHƯƠNG)[ \t]+[IVXLCDM\d]+\b", re.MULTILINE)
VI_LOWER = "a-zàáảãạăắằẳẵặâấầẩẫậèéẻẽẹêếềểễệìíỉĩịòóỏõọôốồổỗộơớờởỡợùúủũụưứừửữựỳýỷỹỵđ"
# A newline between two lowercase letters = a line broken in the middle of a phrase.
HARD_WRAP_RE = re.compile(f"[{VI_LOWER}]\n[{VI_LOWER}]")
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
    # Named laws not in the alias table keep their title, e.g. "LUẬT CÁC TỔ CHỨC TÍN DỤNG 2024".
    m_named = re.search(r"\b(19\d\d|20\d\d)$", doc_id.strip())
    if m_named:
        return int(m_named.group(1))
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
    n_newlines = 0
    n_wrapped_newlines = 0
    baseline_chunk_count = 0
    total_bytes = 0
    n_qd_ubnd = 0
    nhnn_years: Counter = Counter()
    # Issue year: the year in the document number if any, else the header date
    # ("ngày .. tháng .. năm YYYY") - the same rule `match_citation` uses for coverage.
    header_year = {d.filename: d.year for d in load_corpus_docs(corpus_dir)}

    for fname in files:
        nfc_name = unicodedata.normalize("NFC", fname)
        did = filename_to_doc_id(nfc_name)
        dtype = extract_doc_type_from_id(did)
        doc_types[dtype] += 1

        total_bytes += (corpus_dir / fname).stat().st_size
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

        m_year = YEAR_IN_ID_RE.search(did)
        yr = int(m_year.group(1)) if m_year else header_year.get(nfc_name)
        if yr and 1980 <= yr <= 2026:
            years[yr] += 1
        if "/QĐ-UBND" in did:
            n_qd_ubnd += 1
        if "NHNN" in did:
            nhnn_years[yr or 0] += 1

        dieu_matches = DIEU_RE.findall(txt)
        n_dieu = len(dieu_matches)
        article_counts.append(n_dieu)
        if n_dieu > 0:
            has_dieu += 1
        if CHUONG_RE.search(txt):
            has_chuong += 1
        if KHOAN_RE.search(txt):
            has_khoan += 1

        # Hard line wrapping in the middle of a lowercase phrase (whole document)
        n_wrap = len(HARD_WRAP_RE.findall(txt))
        n_newlines += txt.count("\n")
        n_wrapped_newlines += n_wrap
        if n_wrap:
            hard_wrap_files += 1

    arr_c = np.array(char_lens)
    arr_w = np.array(word_lens)
    arr_a = np.array(article_counts)
    n_types = sum(doc_types.values())
    n_nhnn = sum(nhnn_years.values())
    return {
        "n_files": len(files),
        "total_mb": round(total_bytes / 1e6, 1),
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
            "wrapped_newline_pct_of_all_newlines": round(100 * n_wrapped_newlines / max(1, n_newlines), 2),
            "mean_articles_when_present": float(arr_a[arr_a > 0].mean()) if (arr_a > 0).any() else 0.0,
            "total_articles": int(arr_a.sum()),
        },
        "doc_types": dict(doc_types.most_common()),
        "doc_types_pct": {k: round(100 * v / n_types, 1) for k, v in doc_types.most_common()},
        "qd_ubnd_count": n_qd_ubnd,
        "qd_ubnd_pct_of_qd": round(100 * n_qd_ubnd / max(1, doc_types["QĐ"]), 1),
        "nhnn_files": n_nhnn,
        "nhnn_years": {int(k): int(v) for k, v in sorted(nhnn_years.items())},
        "nhnn_files_2001_2022": sum(v for k, v in nhnn_years.items() if 2001 <= k <= 2022),
        "years": {int(k): int(v) for k, v in sorted(years.items())},
        "baseline_chunk_estimate": baseline_chunk_count,
        "_raw_word_lens": word_lens,
        "_raw_char_lens": char_lens,
    }


def analyze_crawl_sheet(res_xlsx: Path, docs_by_id: dict, verified_ids: set[str]) -> dict:
    """Sheet 2 of RES.xlsx: citation frequency of 311 IDs with a "Đã Crawl" (crawled) marker.

    The sheet has no QA text, so presence is reported two ways: a raw number lookup, and
    membership in `verified_ids` (documents verified by `match_citation` against RES answers).
    """
    sheet = pd.read_excel(res_xlsx, sheet_name=1)
    ids = sheet["Số hiệu Văn bản"].astype(str).map(normalize_doc_id)
    crawled = sheet["Đã Crawl"].astype(str).str.strip().str.lower().eq("r")
    crawled_ids = ids[crawled].tolist()
    raw = sorted(i for i in crawled_ids if i in docs_by_id)
    verified = sorted(i for i in crawled_ids if i in verified_ids)
    return {
        "n_ids": len(sheet),
        "n_crawled": int(crawled.sum()),
        "raw_number_match_crawled": raw,
        "verified_crawled_in_corpus": verified,
        "n_verified_crawled_in_corpus": len(verified),
        "raw_number_match_n_ids": int(ids.map(lambda i: i in docs_by_id).sum()),
        "verified_n_ids_in_corpus": int(ids.map(lambda i: i in verified_ids).sum()),
    }


def length_and_style(df: pd.DataFrame) -> dict:
    """Question/answer length and answer-style statistics of a set of RES rows."""
    q_words = df["question"].map(lambda s: len(s.split())).to_numpy()
    a_words = df["answer"].map(lambda s: len(s.split())).to_numpy()
    q_chars = df["question"].str.len().to_numpy()
    a_chars = df["answer"].str.len().to_numpy()
    starts_can_cu = int(df["answer"].str.match(r"^\s*(?:Căn cứ|Theo)\b", case=False).sum())
    has_bullet = int(df["answer"].str.contains(r"(?:^|\n)\s*[\-\+]\s+", regex=True).sum())
    cites_dieu = int(df["answer"].str.contains(r"\bĐiều\s+\d+", case=False, regex=True).sum())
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
    }


def analyze_res(df: pd.DataFrame, docs_by_id: dict) -> dict:
    q_words = df["question"].map(lambda s: len(s.split())).to_numpy()
    a_words = df["answer"].map(lambda s: len(s.split())).to_numpy()

    n_explicit_ref = int((df["doc_ids"].str.len() > 0).sum())
    n_all_ref = int((df["all_doc_ids"].str.len() > 0).sum())

    # Coverage. "raw" = the cited number exists in the corpus (filename or header "Số:" field);
    # "verified" = same number AND same document (issue year / province agree, see match_citation).
    qa_texts = (df["question"] + "\n" + df["answer"]).tolist()
    excel_ids = [[normalize_doc_id(i) for i in ids] for ids in df["doc_ids"]]

    aliases = df["alias_doc_ids"].tolist()
    verified_excel = [verified_doc_ids(ids, t, docs_by_id, al) for ids, t, al in zip(excel_ids, qa_texts, aliases)]
    verified_all = [verified_doc_ids(ids, t, docs_by_id, al) for ids, t, al in zip(df["all_doc_ids"], qa_texts, aliases)]
    explicit_hits_raw = sum(any(i in docs_by_id for i in ids) for ids in excel_ids)
    all_hits_raw = sum(any(i in docs_by_id for i in ids) for ids in df["all_doc_ids"])
    explicit_hits = sum(bool(v) for v in verified_excel)
    all_hits = sum(bool(v) for v in verified_all)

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

    n_cites = max(1, sum(cite_counts.values()))
    unique_explicit_ids = {i for ids in excel_ids for i in ids}
    unique_all_ids = {i for ids in df["all_doc_ids"] for i in ids}
    raw_explicit_ids = sorted(i for i in unique_explicit_ids if i in docs_by_id)
    raw_all_ids = sorted(i for i in unique_all_ids if i in docs_by_id)
    matched_explicit_ids = sorted(set().union(*verified_excel))
    matched_all_ids = sorted(set().union(*verified_all))

    return {
        **length_and_style(df),
        "citations_and_coverage": {
            "questions_with_excel_doc_id": n_explicit_ref,
            "questions_without_excel_doc_id": len(df) - n_explicit_ref,
            "questions_without_excel_doc_id_pct": round(100 * (len(df) - n_explicit_ref) / len(df), 2),
            "questions_with_any_recovered_citation": n_all_ref,
            "questions_with_any_recovered_citation_pct": round(100 * n_all_ref / len(df), 2),
            "recovered_among_missing": int(
                ((df["doc_ids"].str.len() == 0) & (df["all_doc_ids"].str.len() > 0)).sum()
            ),
            "unique_excel_doc_ids": len(unique_explicit_ids),
            "unique_all_doc_ids": len(unique_all_ids),
            "raw_number_match_unique_excel_doc_ids": len(raw_explicit_ids),
            "raw_number_match_unique_all_doc_ids": len(raw_all_ids),
            "raw_number_match_questions_excel_only": explicit_hits_raw,
            "raw_number_match_questions_all_citations": all_hits_raw,
            "rejected_same_number_different_document": sorted(set(raw_all_ids) - set(matched_all_ids)),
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
        "top_15_issued_2024_2025": sum(
            extract_year_from_id_or_text(cid) in (2024, 2025) for cid, _ in cite_counts.most_common(15)
        ),
        "doc_types": dict(res_types.most_common()),
        "doc_types_pct": {k: round(100 * v / n_cites, 1) for k, v in res_types.most_common()},
        "tt_nhnn_pct_of_citations": round(100 * sum(v for k, v in cite_counts.items() if k.endswith("/TT-NHNN")) / n_cites, 1),
        "years": {int(k): int(v) for k, v in sorted(res_years.items())},
        "citations_2024_2025_pct_of_dated": round(
            100 * (res_years[2024] + res_years[2025]) / max(1, sum(res_years.values())), 1
        ),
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
    paths = get_paths()
    for sname in ("dev", "covered"):
        if not (paths.processed / f"res_{sname}.csv").exists():
            raise SystemExit(f"Missing res_{sname}.csv - run `python scripts/make_splits.py` first.")
    df = load_res()
    docs_by_id = build_corpus_docs_by_id(paths.corpus_dir)

    print("Analyzing corpus files...")
    corpus_stats = analyze_corpus(paths.corpus_dir)
    print(f"Analyzing {len(df):,} RES QA pairs...")
    res_stats = analyze_res(df, docs_by_id)
    # Statistics that drive design choices (answer length -> max_new_tokens, answer style ->
    # prompt) are taken from RES WITHOUT the frozen test split. Only test qids are used here,
    # to exclude those rows; test questions/answers are not analysed.
    test_qids = set(make_splits(df)["test"]["qid"])
    res_stats["design_stats_excluding_test"] = length_and_style(df[~df["qid"].isin(test_qids)])
    res_stats["crawl_sheet"] = analyze_crawl_sheet(
        paths.res_xlsx, docs_by_id, set(res_stats["citations_and_coverage"]["matched_all_doc_id_list"])
    )

    # Coverage of the tuning splits only; the frozen test split is not loaded during development.
    split_cov = {}
    for sname in ("dev", "covered"):
        sdf = load_split(sname)
        texts = (sdf["question"] + "\n" + sdf["answer"]).tolist()
        split_cov[sname] = {
            "total": len(sdf),
            "with_excel_doc_id": int((sdf["doc_ids"].str.len() > 0).sum()),
            "with_any_citation": int((sdf["all_doc_ids"].str.len() > 0).sum()),
            "in_corpus_any_citation": sum(
                bool(verified_doc_ids(ids, t, docs_by_id, al))
                for ids, t, al in zip(sdf["all_doc_ids"], texts, sdf["alias_doc_ids"])
            ),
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
