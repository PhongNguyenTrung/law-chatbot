"""Unit tests for `scripts/analyze_results.py` (paired bootstrap, citation support, table rendering)."""

import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
_SPEC = importlib.util.spec_from_file_location("analyze_results", ROOT / "scripts" / "analyze_results.py")
assert _SPEC and _SPEC.loader
analyze_results = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(analyze_results)


def test_paired_bootstrap_is_deterministic_and_detects_shift():
    a = np.linspace(0.5, 0.9, 50)
    r1 = analyze_results.paired_bootstrap(a + 0.1, a, n_boot=2000)
    r2 = analyze_results.paired_bootstrap(a + 0.1, a, n_boot=2000)
    assert r1 == r2
    assert abs(r1["diff"] - 0.1) < 1e-9
    assert r1["significant"] and r1["wins"] == 50 and r1["losses"] == 0


def test_paired_bootstrap_identical_systems_not_significant():
    a = np.array([0.0, 1.0, 1.0, 0.0])
    r = analyze_results.paired_bootstrap(a, a, n_boot=500)
    assert r["diff"] == 0.0 and not r["significant"]


def test_unsupported_citations_uses_context_text_and_prefixes():
    ctx = "Căn cứ Nghị định số 16/2017/NĐ-CP ngày 17 tháng 02 năm 2017 của Chính phủ"
    pred = "Căn cứ Nghị định 16/2017/NĐ-CP và Thông tư 99/2030/TT-NHNN, Thông báo 6150/TB"
    bad = analyze_results.unsupported_citations(pred, ctx, {"6150/TB-BLĐTBXH"})
    assert bad == ["99/2030/TT-NHNN"]


def test_tables_render_signs_and_bold():
    res = {
        "n_boot": 10000,
        "retrieval": [
            {
                "label": "E4 $-$ E3",
                **{
                    m: {"diff": 0.2, "ci_low": 0.1, "ci_high": 0.3, "significant": True, "wins": 3, "losses": 1}
                    for m in ("Hit@1", "Hit@5", "MRR@10")
                },
            }
        ],
        "generation": [
            {
                "label": "E8 $-$ E9",
                "split": "covered",
                **{
                    m: {"diff": -0.01, "ci_low": -0.03, "ci_high": 0.02, "significant": False, "wins": 1, "losses": 2}
                    for m in ("Cosine_Similarity", "BLEU_Score", "ROUGE_L")
                },
            }
        ],
        "citations": [{"exp": "E8_max_tokens", "split": "dev", "n": 100, "n_citing": 80, "n_unsupported": 3}],
    }
    sig = analyze_results.build_significance_table(res)
    assert "\\textbf{+0,2000 [0,1000; 0,3000]}" in sig
    assert "$-$0,0100 [$-$0,0300; 0,0200]" in sig
    cit = analyze_results.build_citation_table(res)
    assert "E8 & \\texttt{dev} (100) & 80 & 3 & 3,0\\% \\\\" in cit


def test_is_degenerate_detects_phrase_loops_only():
    assert analyze_results.is_degenerate("Căn cứ theo " + "Điều 21, " * 12)
    assert not analyze_results.is_degenerate("Căn cứ theo Điều 21 và Điều 22 của Luật Công đoàn 2024 quy định như sau")
