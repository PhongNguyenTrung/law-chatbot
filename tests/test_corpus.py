"""Tests for corpus filename normalization, citation extraction, and alias resolution."""

from lawrag.data.corpus import (
    extract_citations_from_text,
    filename_to_doc_id,
    normalize_doc_id,
)


def test_filename_to_doc_id():
    assert filename_to_doc_id("14_2022_TT-NHNN.txt") == "14/2022/TT-NHNN"
    assert filename_to_doc_id("_47_2024_QĐ-UBND_2.txt") == "47/2024/QĐ-UBND"
    assert filename_to_doc_id("6150_TB-BLĐTBXH.txt") == "6150/TB-BLĐTBXH"


def test_named_law_alias_resolution():
    assert normalize_doc_id("Bộ luật Lao động 2019") == "45/2019/QH14"
    assert normalize_doc_id("Luật Bảo hiểm xã hội 2024") == "41/2024/QH15"


def test_extract_citations_from_text():
    ans = "Căn cứ tại khoản 2 Điều 17 Thông tư 50/2024/TT-NHNN và Điều 112 Bộ luật Lao động 2019 quy định như sau:"
    cites = extract_citations_from_text(ans)
    assert "50/2024/TT-NHNN" in cites
    assert "45/2019/QH14" in cites
