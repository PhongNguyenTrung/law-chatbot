"""Post-hoc analysis of finished runs: paired bootstrap CIs, citation support, language switches, E5 boost usage.

Reads only `results/*` (and, for the citation check, the corpus files of the retrieved chunks).
Writes `results/analysis_summary.json` and two LaTeX tables:
`report/tables/significance.tex` and `report/tables/citation_support.tex`.

Citation support: a document number cited in an answer counts as *supported* when it appears in the
question or in the text of the retrieved context. The prediction files store chunk metadata
(`filename`, `section`) but not chunk text, so the context text is rebuilt with the same legal chunker
and every chunk of the same (file, section) is included. The rebuilt context is a superset of what the
LLM saw, so the reported unsupported rate is a lower bound.

Usage:
    python scripts/analyze_results.py [--results-dir results] [--corpus-dir data/raw/export_1] [--n-boot 10000]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import unicodedata
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_tables import fmt_vi_float, fmt_vi_int  # noqa: E402

from lawrag.chunking.legal_structure import split_legal_document  # noqa: E402
from lawrag.config import get_paths  # noqa: E402
from lawrag.data.corpus import extract_doc_numbers, read_corpus_doc  # noqa: E402
from lawrag.seed import seed_everything  # noqa: E402

GEN_METRICS = ["Cosine_Similarity", "Jaccard_Similarity", "Token_Overlap", "BLEU_Score", "ROUGE_L"]
GEN_LABELS = ["Cosine", "Jaccard", "Overlap", "BLEU", "ROUGE-L"]
RET_METRICS = ["Hit@1", "Hit@5", "Hit@10", "MRR@10"]

# (system A, system B, split, label) — reports mean(A - B) with a paired bootstrap 95% CI.
GEN_COMPARISONS = [
    ("E8_max_tokens", "E0_baseline", "test", "E8 $-$ E0"),
    ("E8_max_tokens", "E0b_baseline_clean_output", "test", "E8 $-$ E0b"),
    ("E5b_best_retrieval_base_llm", "E0b_baseline_clean_output", "dev", "E5b $-$ E0b"),
    ("E5b_best_retrieval_base_llm", "E0b_baseline_clean_output", "covered", "E5b $-$ E0b"),
    ("E8_max_tokens", "E7_legal_prompt", "dev", "E8 $-$ E7"),
    ("E8_max_tokens", "E9_context_integration", "dev", "E8 $-$ E9"),
    ("E8_max_tokens", "E9_context_integration", "covered", "E8 $-$ E9"),
]
RET_COMPARISONS = [
    ("E1_legal_chunk", "E0_baseline", "E1 $-$ E0"),
    ("E2a_bkai_biencoder", "E1_legal_chunk", "E2a $-$ E1"),
    ("E3a_bm25_only", "E2a_bkai_biencoder", "E3a $-$ E2a"),
    ("E3_hybrid_rrf", "E2a_bkai_biencoder", "E3 $-$ E2a"),
    ("E4_hybrid_rerank", "E3_hybrid_rrf", "E4 $-$ E3"),
    ("E5_doc_boost", "E4_hybrid_rerank", "E5 $-$ E4"),
]
CITATION_RUNS = [
    ("E6_instruct_llm", "dev"),
    ("E7_legal_prompt", "dev"),
    ("E8_max_tokens", "dev"),
    ("E9_context_integration", "dev"),
    ("E6_instruct_llm", "covered"),
    ("E7_legal_prompt", "covered"),
    ("E8_max_tokens", "covered"),
    ("E9_context_integration", "covered"),
    ("E8_max_tokens", "test"),
]
LANG_RUNS = [
    "E0b_baseline_clean_output",
    "E5b_best_retrieval_base_llm",
    "E6_instruct_llm",
    "E7_legal_prompt",
    "E8_max_tokens",
    "E9_context_integration",
]
CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff]")


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 42) -> dict:
    """Mean of the paired difference `a - b` with a percentile bootstrap 95% CI."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boots = d[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "diff": float(d.mean()),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "significant": bool(lo > 0 or hi < 0),
        "n": int(len(d)),
        "wins": int((d > 0).sum()),
        "losses": int((d < 0).sum()),
    }


def is_degenerate(text: str, min_repeats: int = 10, max_ngram: int = 4) -> bool:
    """True when some 1..`max_ngram`-word phrase repeats back-to-back at least `min_repeats` times."""
    toks = re.sub(r"[^\w\s]", " ", str(text).lower()).split()
    for n in range(1, max_ngram + 1):
        for start in range(n):
            grams = [tuple(toks[i : i + n]) for i in range(start, len(toks) - n + 1, n)]
            run = 1
            for prev, cur in zip(grams, grams[1:]):
                run = run + 1 if cur == prev else 1
                if run >= min_repeats:
                    return True
    return False


def _norm_id(s: str) -> str:
    return unicodedata.normalize("NFC", str(s)).upper()


def unsupported_citations(prediction: str, support_text: str, support_ids: set[str]) -> list[str]:
    """Document numbers cited in `prediction` that occur neither in `support_text` nor in `support_ids`.

    A cited number that is a prefix of a supported one (`6150/TB` vs `6150/TB-BLĐTBXH`) counts as supported,
    because the number regex sometimes stops early on glued issuer codes.
    """
    known = {_norm_id(x) for x in extract_doc_numbers(support_text)} | {_norm_id(x) for x in support_ids}
    text_up = _norm_id(support_text)
    bad = []
    for cid in dict.fromkeys(_norm_id(x) for x in extract_doc_numbers(prediction)):
        if cid in known or cid in text_up or any(k.startswith(cid) for k in known):
            continue
        bad.append(cid)
    return bad


class ContextRebuilder:
    """Rebuild the text of retrieved chunks from the corpus (prediction files keep only chunk metadata)."""

    def __init__(self, corpus_dir: Path):
        self.corpus_dir = corpus_dir
        self.by_nfc = {unicodedata.normalize("NFC", f): f for f in os.listdir(corpus_dir) if f.endswith(".txt")}

    @lru_cache(maxsize=4096)
    def _sections(self, filename: str) -> dict[str, str]:
        real = self.by_nfc.get(unicodedata.normalize("NFC", filename))
        if real is None:
            return {}
        path = self.corpus_dir / real
        meta = read_corpus_doc(path)
        raw = path.read_text(encoding="utf-8", errors="ignore")
        out: dict[str, list[str]] = {}
        for section, text in split_legal_document(raw, doc_id=meta.doc_id, year=meta.year):
            out.setdefault(section, []).append(text)
        return {k: "\n".join(v) for k, v in out.items()}

    def text(self, chunks: list[dict]) -> str:
        parts = []
        for c in chunks:
            secs = self._sections(c.get("filename", ""))
            parts.append(secs.get(c.get("section", ""), "") or "\n".join(secs.values()))
        return "\n".join(parts)


def _metrics(results_dir: Path, exp: str, split: str) -> pd.DataFrame:
    return pd.read_csv(results_dir / f"{exp}_{split}_metrics.csv").set_index("qid")


def _retrieval(results_dir: Path, exp: str, split: str) -> pd.DataFrame:
    return pd.read_csv(results_dir / f"{exp}_{split}_retrieval.csv").set_index("qid")


def analyze(results_dir: Path, corpus_dir: Path | None, n_boot: int) -> dict:
    out: dict = {"n_boot": n_boot, "generation": [], "retrieval": [], "citations": [], "language_switch": []}

    for a, b, split, label in GEN_COMPARISONS:
        A, B = _metrics(results_dir, a, split), _metrics(results_dir, b, split)
        B = B.loc[A.index]
        row = {"label": label, "split": split, "a": a, "b": b}
        row.update({m: paired_bootstrap(A[m].values, B[m].values, n_boot) for m in GEN_METRICS})
        out["generation"].append(row)

    for a, b, label in RET_COMPARISONS:
        A, B = _retrieval(results_dir, a, "covered"), _retrieval(results_dir, b, "covered")
        B = B.loc[A.index]
        row = {"label": label, "split": "covered", "a": a, "b": b}
        row.update({m: paired_bootstrap(A[m].values, B[m].values, n_boot) for m in RET_METRICS})
        out["retrieval"].append(row)

    for split in ("covered", "dev"):
        A = _retrieval(results_dir, "E5_doc_boost", split)
        B = _retrieval(results_dir, "E4_hybrid_rerank", split).loc[A.index]
        out[f"e5_identical_rankings_{split}"] = [int((A.retrieved_doc_ids == B.retrieved_doc_ids).sum()), int(len(A))]
        if corpus_dir and corpus_dir.exists():
            from lawrag.data.corpus import build_corpus_doc_index
            from lawrag.retrieval.doc_filter import extract_query_doc_hints

            in_corpus = build_corpus_doc_index(corpus_dir)
            fired = [
                int(q)
                for q, question in A["question"].items()
                if any(d in in_corpus for d in extract_query_doc_hints(question, corpus_dir=corpus_dir))
            ]
            out[f"e5_boost_fired_{split}"] = {
                "qids": fired,
                "n": int(len(A)),
                "e4_hit1_on_fired": int(B.loc[fired, "Hit@1"].sum()) if fired else 0,
            }

    # E8 vs E9 with E9's degenerate (looping) outputs removed, to see how much of the gap they explain.
    for split in ("dev", "covered"):
        A = _metrics(results_dir, "E8_max_tokens", split)
        B = _metrics(results_dir, "E9_context_integration", split).loc[A.index]
        degen = [int(q) for q, t in B["prediction"].fillna("").items() if is_degenerate(t)]
        keep = ~A.index.isin(degen)
        out[f"e8_e9_{split}_excluding_degenerate"] = {
            "degenerate_qids": degen,
            **{m: float((A[m] - B[m])[keep].mean()) for m in GEN_METRICS},
        }

    for exp in LANG_RUNS:
        for split in ("dev", "covered"):
            d = _metrics(results_dir, exp, split)
            n = int(d.prediction.fillna("").map(lambda t: bool(CJK_RE.search(t))).sum())
            out["language_switch"].append({"exp": exp, "split": split, "n_cjk": n, "n": int(len(d))})

    rebuilder = ContextRebuilder(corpus_dir) if corpus_dir and corpus_dir.exists() else None
    out["citation_context"] = "rebuilt_chunk_text" if rebuilder else "doc_ids_only"
    for exp, split in CITATION_RUNS:
        preds = pd.read_csv(results_dir / f"{exp}_{split}_predictions.csv")
        qs = _metrics(results_dir, exp, split)["question"]
        n_cite = n_bad = 0
        examples = []
        for _, r in preds.iterrows():
            pred = str(r.prediction) if isinstance(r.prediction, str) else ""
            if not extract_doc_numbers(pred):
                continue
            n_cite += 1
            chunks = json.loads(r.retrieved_chunks_json) if isinstance(r.retrieved_chunks_json, str) else []
            ids = {c.get("doc_id", "") for c in chunks} | {c.get("header_id") or "" for c in chunks}
            ctx = rebuilder.text(chunks) if rebuilder else ""
            bad = unsupported_citations(pred, f"{qs.loc[r.qid]}\n{ctx}", ids)
            if bad:
                n_bad += 1
                examples.append({"qid": int(r.qid), "unsupported": bad[:3]})
        out["citations"].append(
            {"exp": exp, "split": split, "n": int(len(preds)), "n_citing": n_cite, "n_unsupported": n_bad, "examples": examples}
        )
    return out


def _fmt_diff(r: dict) -> str:
    def v(x: float) -> str:
        return fmt_vi_float(0.0 if round(x, 4) == 0 else x)

    s = f"{v(r['diff'])} [{v(r['ci_low'])}; {v(r['ci_high'])}]"
    s = s.replace("[-", "[$-$").replace("; -", "; $-$")
    if s.startswith("-"):
        s = "$-$" + s[1:]
    elif not s.startswith("0,0000 "):
        s = "+" + s
    return f"\\textbf{{{s}}}" if r["significant"] else s


def build_significance_table(res: dict) -> str:
    lines = [
        "% Bảng sinh tự động bởi scripts/analyze_results.py — không sửa tay",
        "\\begin{table}[H]",
        "\\centering",
        "\\caption{Chênh lệch trung bình ghép cặp và khoảng tin cậy 95\\% (bootstrap, "
        f"{fmt_vi_int(res['n_boot'])} lần lấy mẫu lại) của hệ thống trước trừ hệ thống sau. "
        "Cột Thắng/thua đếm số câu hệ thống trước cao hơn/thấp hơn theo MRR@10 (Phần A) và ROUGE-L (Phần B). "
        "In đậm: khoảng tin cậy không chứa 0.}",
        "\\label{tab:significance}",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{3pt}",
        "\\begin{tabular}{llrlll}",
        "\\toprule",
        "\\multicolumn{6}{l}{\\emph{Phần A: tầng truy hồi trên \\texttt{covered} (69 câu)}} \\\\",
        "\\midrule",
        "\\textbf{So sánh} & & \\textbf{Thắng/thua} & \\textbf{Hit@1} & \\textbf{Hit@5} & \\textbf{MRR@10} \\\\",
        "\\midrule",
    ]
    for r in res["retrieval"]:
        wl = f"{r['MRR@10']['wins']}/{r['MRR@10']['losses']}"
        lines.append(
            f"{r['label']} & & {wl} & {_fmt_diff(r['Hit@1'])} & {_fmt_diff(r['Hit@5'])} & {_fmt_diff(r['MRR@10'])} \\\\"
        )
    lines += [
        "\\midrule",
        "\\multicolumn{6}{l}{\\emph{Phần B: câu trả lời đầu-cuối}} \\\\",
        "\\midrule",
        "\\textbf{So sánh} & \\textbf{Tập} & \\textbf{Thắng/thua} & \\textbf{Cosine} & \\textbf{BLEU} & \\textbf{ROUGE-L} \\\\",
        "\\midrule",
    ]
    for r in res["generation"]:
        wl = f"{r['ROUGE_L']['wins']}/{r['ROUGE_L']['losses']}"
        split = r["split"].replace("_", "\\_")
        lines.append(
            f"{r['label']} & \\texttt{{{split}}} & {wl} & {_fmt_diff(r['Cosine_Similarity'])} & "
            f"{_fmt_diff(r['BLEU_Score'])} & {_fmt_diff(r['ROUGE_L'])} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(lines)


def build_citation_table(res: dict) -> str:
    name = {
        "E6_instruct_llm": "E6",
        "E7_legal_prompt": "E7",
        "E8_max_tokens": "E8",
        "E9_context_integration": "E9",
    }
    lines = [
        "% Bảng sinh tự động bởi scripts/analyze_results.py — không sửa tay",
        "\\begin{table}[H]",
        "\\centering",
        "\\caption{Câu trả lời nêu số hiệu văn bản không có trong câu hỏi lẫn 5 đoạn ngữ cảnh. "
        "Tỉ lệ tính trên toàn bộ số câu của tập.}",
        "\\label{tab:citation_support}",
        "\\small",
        "\\begin{tabular}{llrrr}",
        "\\toprule",
        "\\textbf{Mã} & \\textbf{Tập} & \\textbf{Có nêu số hiệu} & \\textbf{Số hiệu ngoài ngữ cảnh} & \\textbf{Tỉ lệ} \\\\",
        "\\midrule",
    ]
    prev = None
    for r in res["citations"]:
        if prev is not None and r["split"] != prev:
            lines.append("\\midrule")
        prev = r["split"]
        rate = fmt_vi_float(100 * r["n_unsupported"] / r["n"], decimals=1) + "\\%"
        lines.append(
            f"{name[r['exp']]} & \\texttt{{{r['split']}}} ({r['n']}) & {r['n_citing']} & {r['n_unsupported']} & {rate} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(lines)


def main() -> None:
    paths = get_paths()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results-dir", type=Path, default=paths.results)
    ap.add_argument("--corpus-dir", type=Path, default=paths.corpus_dir)
    ap.add_argument("--tables-dir", type=Path, default=Path(__file__).resolve().parents[1] / "report" / "tables")
    ap.add_argument("--n-boot", type=int, default=10000)
    args = ap.parse_args()

    seed_everything(42)
    res = analyze(args.results_dir, args.corpus_dir, args.n_boot)
    (args.results_dir / "analysis_summary.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    args.tables_dir.mkdir(parents=True, exist_ok=True)
    (args.tables_dir / "significance.tex").write_text(build_significance_table(res), encoding="utf-8")
    (args.tables_dir / "citation_support.tex").write_text(build_citation_table(res), encoding="utf-8")

    print(f"citation context: {res['citation_context']}")
    for r in res["citations"]:
        print(f"  {r['exp']:<24} {r['split']:<8} citing {r['n_citing']:>3}/{r['n']}  unsupported {r['n_unsupported']:>3}")
    for r in res["language_switch"]:
        print(f"  CJK {r['exp']:<28} {r['split']:<8} {r['n_cjk']}/{r['n']}")
    print("  E5==E4 rankings:", res["e5_identical_rankings_covered"], res["e5_identical_rankings_dev"])


if __name__ == "__main__":
    main()
