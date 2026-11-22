"""Tests for corpus filename normalization, citation extraction, alias resolution and citation matching."""

from lawrag.data.corpus import (
    CorpusDoc,
    cited_years,
    drop_truncated_ids,
    extract_citations_from_text,
    filename_to_doc_id,
    match_citation,
    normalize_doc_id,
    repair_truncated_ids,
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


def test_extract_citations_stops_at_id_boundary():
    assert extract_citations_from_text("Thông tư 40/2024/TT-NHNNBổ sung") == ["40/2024/TT-NHNN"]
    assert extract_citations_from_text("Thông tư 40/2024/TT-NHNN- Chuyển tiếp") == ["40/2024/TT-NHNN"]
    assert extract_citations_from_text("Quyết định 145/QĐ-TTg năm 2024") == ["145/QĐ-TTG"]
    assert extract_citations_from_text("Nghị định 52/2024 quy định") == []  # no issuer -> not an ID


def test_truncated_ids():
    assert repair_truncated_ids(["11/2023/QĐ-TT"], ["11/2023/QĐ-TTG"]) == ["11/2023/QĐ-TTG"]
    assert drop_truncated_ids(["50/2024/TT", "50/2024/TT-NHNN", "52/2024/NĐ-CP"]) == ["50/2024/TT-NHNN", "52/2024/NĐ-CP"]


def test_cited_years_forms():
    assert cited_years("145/QĐ-TTG", "theo Quyết định 145/QĐ-TTg năm 2024 của Thủ tướng") == [2024]
    assert cited_years("282/QĐ-TTG", "ban hành kèm Quyết định 282/QĐ-TTg/2018?") == [2018]
    assert cited_years("595/QĐ-BHXH", "Quyết định 595/QĐ-BHXH ngày 14/4/2017") == [2017]
    assert cited_years("595/QĐ-BHXH", "Quyết định 595/QĐ-BHXH quy định") == []
    # whole-ID only: must not pick up the year of 145/QĐ-TTg
    assert cited_years("45/QĐ-TTG", "Quyết định 145/QĐ-TTg năm 2016") == []


def _doc(doc_id: str, year: int | None, place: str | None = None) -> CorpusDoc:
    return CorpusDoc(filename=f"{doc_id}.txt", doc_id=doc_id, header_id=doc_id, year=year, place=place)


def test_match_citation_rejects_same_number_other_year():
    idx = {"145/QĐ-TTG": [_doc("145/QĐ-TTG", 2016)]}
    assert match_citation("145/QĐ-TTG", "Quyết định 145/QĐ-TTg năm 2024", idx) == []
    assert match_citation("145/QĐ-TTG", "Quyết định 145/QĐ-TTg năm 2016", idx)
    # mentioned without any year -> cannot be verified
    assert match_citation("145/QĐ-TTG", "Quyết định 145/QĐ-TTg quy định", idx) == []


def test_match_citation_trusts_year_in_id_and_aliases():
    idx = {"14/2022/TT-NHNN": [_doc("14/2022/TT-NHNN", 2022)], "14/VBHN-VPQH": [_doc("14/VBHN-VPQH", 2017)]}
    assert match_citation("14/2022/TT-NHNN", "Thông tư 14/2022/TT-NHNN", idx)
    # ID produced by NAMED_LAW_ALIASES, never written as a number in the text
    assert match_citation("14/VBHN-VPQH", "Luật An toàn, vệ sinh lao động quy định", idx)


def test_match_citation_rejects_unwritten_non_alias_id():
    # e.g. an Excel ID the answer spells differently ("07/VBHN - VPQH năm 2013")
    idx = {"07/VBHN-BNV": [_doc("07/VBHN-BNV", 2015)]}
    assert match_citation("07/VBHN-BNV", "Văn bản hợp nhất 07/VBHN - BNV năm 2013", idx) == []


def test_match_citation_local_issuer_needs_province():
    idx = {"47/2024/QĐ-UBND": [_doc("47/2024/QĐ-UBND", 2024, "BẮC NINH"), _doc("47/2024/QĐ-UBND", 2024, "HÀ NAM")]}
    hits = match_citation("47/2024/QĐ-UBND", "Quyết định 47/2024/QĐ-UBND của UBND tỉnh Hà Nam", idx)
    assert [d.place for d in hits] == ["HÀ NAM"]
    assert match_citation("47/2024/QĐ-UBND", "Quyết định 47/2024/QĐ-UBND", idx) == []
