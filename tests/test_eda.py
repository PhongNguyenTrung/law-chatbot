"""Tests for the regexes / helpers in scripts/eda.py that feed numbers into the report."""

import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location("eda", Path(__file__).resolve().parents[1] / "scripts" / "eda.py")
eda = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(eda)


def test_dieu_re_counts_headings_not_wrapped_references():
    txt = "Điều 1. Phạm vi điều chỉnh\nNội dung theo quy định tại\nĐiều 5 Nghị định này và\nđiều 12 của Luật.\nĐIỀU 2: Hiệu lực"
    assert len(eda.DIEU_RE.findall(txt)) == 2


def test_chuong_re_counts_headings_only():
    txt = "Chương I\nQUY ĐỊNH CHUNG\ntheo quy định tại\nchương II của Luật\nCHƯƠNG III. ĐIỀU KHOẢN THI HÀNH"
    assert len(eda.CHUONG_RE.findall(txt)) == 2


def test_hard_wrap_re_is_lowercase_only():
    assert eda.HARD_WRAP_RE.search("người lao\nđộng")
    assert not eda.HARD_WRAP_RE.search("Điều 1. Phạm vi điều chỉnh\nĐiều 2. Hiệu lực")
    assert not eda.HARD_WRAP_RE.search("quy định\nƯu tiên")  # uppercase Vietnamese letter after newline


def test_year_from_named_law_and_ids():
    assert eda.extract_year_from_id_or_text("LUẬT CÁC TỔ CHỨC TÍN DỤNG 2024") == 2024
    assert eda.extract_year_from_id_or_text("LUẬT NGÂN HÀNG NHÀ NƯỚC VIỆT NAM NĂM 2010") == 2010
    assert eda.extract_year_from_id_or_text("52/2024/NĐ-CP") == 2024
    assert eda.extract_year_from_id_or_text("6150/TB-BLĐTBXH") is None


def test_analyze_res_smoke():
    import pandas as pd

    df = pd.DataFrame(
        {
            "qid": [0, 1],
            "question": ["Câu hỏi một?", "Câu hỏi hai?"],
            "answer": ["Căn cứ Điều 5 Thông tư 14/2022/TT-NHNN quy định như sau:\n- a", "Theo quy định thì có."],
            "doc_ids": [["14/2022/TT-NHNN"], []],
            "all_doc_ids": [["14/2022/TT-NHNN"], []],
            "alias_doc_ids": [[], []],
        }
    )
    stats = eda.analyze_res(df, docs_by_id={})
    assert stats["n_questions"] == 2
    assert stats["style"]["starts_with_can_cu_or_theo_count"] == 2
    assert stats["citations_and_coverage"]["questions_covered_all_citations"] == 0
    assert eda.length_and_style(df.iloc[:1])["n_questions"] == 1
