"""Unit tests for `scripts/make_tables.py` (Vietnamese formatting, bolding best row, missing-row fallback)."""

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location("make_tables", ROOT / "scripts" / "make_tables.py")
assert _SPEC and _SPEC.loader
make_tables = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(make_tables)


def test_fmt_vi_float_and_int():
    assert make_tables.fmt_vi_float(0.34782, decimals=4) == "0,3478"
    assert make_tables.fmt_vi_float(0.34782, decimals=4, bold=True) == "\\textbf{0,3478}"
    assert make_tables.fmt_vi_float(2386.73, decimals=1) == "2.386,7"
    assert make_tables.fmt_vi_float(None) == "--"
    assert make_tables.fmt_vi_int(16439) == "16.439"


def test_generate_all_tables_with_partial_and_complete_summaries(tmp_path: Path):
    rdir = tmp_path / "results"
    tdir = tmp_path / "tables"
    fdir = tmp_path / "figures"
    rdir.mkdir()

    # Write 2 retrieval summaries and 2 generation + test summaries
    (rdir / "E0_baseline_covered_retrieval_summary.json").write_text(
        json.dumps({"summary": {"Hit@1": 0.15, "Hit@5": 0.30, "Hit@10": 0.40, "MRR@10": 0.21, "elapsed_sec": 0.8}}),
        encoding="utf-8",
    )
    (rdir / "E3a_bm25_only_covered_retrieval_summary.json").write_text(
        json.dumps({"summary": {"Hit@1": 0.3478, "Hit@5": 0.5072, "Hit@10": 0.6087, "MRR@10": 0.4262, "elapsed_sec": 1.42}}),
        encoding="utf-8",
    )
    (rdir / "E0_baseline_dev_summary.json").write_text(
        json.dumps({"summary": {"Cosine_Similarity": 0.52, "Jaccard_Similarity": 0.11, "Token_Overlap": 0.45, "BLEU_Score": 0.08, "ROUGE_L": 0.14, "avg_pred_words": 890.2}}),
        encoding="utf-8",
    )
    (rdir / "E9_context_integration_dev_summary.json").write_text(
        json.dumps({"summary": {"Cosine_Similarity": 0.78, "Jaccard_Similarity": 0.31, "Token_Overlap": 0.56, "BLEU_Score": 0.32, "ROUGE_L": 0.36, "avg_pred_words": 340.5}}),
        encoding="utf-8",
    )
    (rdir / "E0_baseline_test_summary.json").write_text(
        json.dumps({"summary": {"Cosine_Similarity": 0.50, "Jaccard_Similarity": 0.10, "Token_Overlap": 0.42, "BLEU_Score": 0.07, "ROUGE_L": 0.13, "avg_pred_words": 880.0}}),
        encoding="utf-8",
    )
    (rdir / "E8_max_tokens_test_summary.json").write_text(
        json.dumps({"summary": {"Cosine_Similarity": 0.77, "Jaccard_Similarity": 0.30, "Token_Overlap": 0.55, "BLEU_Score": 0.31, "ROUGE_L": 0.35, "avg_pred_words": 335.0}}),
        encoding="utf-8",
    )

    written = make_tables.generate_all_tables(rdir, tdir, fdir)
    assert (tdir / "retrieval_ablation.tex").exists()
    assert (tdir / "generation_ablation.tex").exists()
    assert (tdir / "final_test_results.tex").exists()
    assert (fdir / "ablation_progression.pdf").exists()
    assert len(written) == 5

    ret_tex = (tdir / "retrieval_ablation.tex").read_text(encoding="utf-8")
    assert "\\textbf{0,3478}" in ret_tex
    assert "0,1500" in ret_tex
    assert "E5 &" in ret_tex and "--" in ret_tex  # unrun rows render cleanly as '--'

    test_tex = (tdir / "final_test_results.tex").read_text(encoding="utf-8")
    assert "Chênh lệch so với E0" in test_tex
    assert "+0,2700" in test_tex
