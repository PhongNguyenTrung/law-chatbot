"""Tests for corpus filename normalization, citation extraction, alias resolution and citation matching."""

from lawrag.data.corpus import CorpusDoc, extract_doc_numbers, filename_to_doc_id, read_corpus_doc
from lawrag.data.labels import (
    cited_years,
    drop_truncated_ids,
    extract_citations_from_text,
    extract_citations_with_aliases,
    law_number_names,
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
    assert normalize_doc_id("Bộ luật Lao động năm 2019") == "45/2019/QH14"
    assert normalize_doc_id("Luật Bảo hiểm xã hội 2024") == "41/2024/QH15"


def test_named_law_variants_fold_to_one_id():
    canon = "LUẬT CÁC TỔ CHỨC TÍN DỤNG 2024"
    for title in (
        "Luật Các tổ chức tín dụng 2024",
        "Luật Các tổ chức tín dụng năm 2024",
        "Luật Tổ chức tín dụng 2024",
        "Luật tổ chức các tín dụng 2024",
        "Luật các tổ chức tín dụng mới nhất năm 2024",
    ):
        assert normalize_doc_id(title) == canon
    # an amending law is a different document
    assert normalize_doc_id("Luật Các tổ chức tín dụng sửa đổi 2017") == "LUẬT CÁC TỔ CHỨC TÍN DỤNG SỬA ĐỔI 2017"


def test_two_laws_are_not_merged():
    for text in (
        "Căn cứ Điều 5 Luật Việc làm, khoản 2 Điều 3 Bộ luật Lao động 2019 quy định",
        "theo Luật Việc làm và Bộ luật Lao động 2019",
    ):
        assert extract_citations_with_aliases(text) == (["45/2019/QH14"], {"45/2019/QH14"})


def test_laws_joined_by_va_are_split_except_amending_laws():
    assert extract_citations_from_text("theo Luật Việc làm và Luật Đất đai 2024 quy định") == ["LUẬT ĐẤT ĐAI 2024"]
    assert extract_citations_from_text("Luật Cán bộ, công chức và Luật Viên chức sửa đổi 2019") == [
        "LUẬT CÁN BỘ, CÔNG CHỨC VÀ LUẬT VIÊN CHỨC SỬA ĐỔI 2019"
    ]
    assert extract_citations_from_text("Luật Hôn nhân và gia đình 2014") == ["LUẬT HÔN NHÂN VÀ GIA ĐÌNH 2014"]


def test_law_number_gets_the_law_name():
    texts = ["Luật Tổ chức chính quyền địa phương 2025 số 72/2025/QH15 quy định"]
    assert law_number_names(texts) == {"72/2025/QH15": "LUẬT TỔ CHỨC CHÍNH QUYỀN ĐỊA PHƯƠNG 2025"}
    # numbers of laws that are in the corpus keep their number (alias target or not)
    assert law_number_names(["Bộ luật Lao động số 45/2019/QH14"]) == {}
    assert law_number_names(["Luật Đấu thầu 2023 số 22/2023/QH15", "Luật Nhà ở 2020 số 99/2023/QH15"]) == {
        "22/2023/QH15": "LUẬT ĐẤU THẦU 2023"
    }


def test_named_law_with_comma_in_title():
    cites, aliased = extract_citations_with_aliases("Luật An toàn, vệ sinh lao động 2015 quy định")
    assert cites == ["84/2015/QH13"] and aliased == {"84/2015/QH13"}
    # a comma between two laws still separates them
    assert extract_citations_from_text("Luật Doanh nghiệp, Luật Đầu tư 2020") == ["LUẬT ĐẦU TƯ 2020"]


def test_extract_citations_from_text():
    ans = "Căn cứ tại khoản 2 Điều 17 Thông tư 50/2024/TT-NHNN và Điều 112 Bộ luật Lao động 2019 quy định như sau:"
    cites = extract_citations_from_text(ans)
    assert "50/2024/TT-NHNN" in cites
    assert "45/2019/QH14" in cites


def test_extract_citations_stops_at_id_boundary():
    assert extract_citations_from_text("Thông tư 40/2024/TT-NHNNBổ sung") == ["40/2024/TT-NHNN"]
    assert extract_citations_from_text("Thông tư 50/2024/TT-NHNNngày 31/10") == ["50/2024/TT-NHNN"]
    assert extract_citations_from_text("Quyết định 145/QĐ-TTgngày 1/2") == ["145/QĐ-TTG"]
    # known issuer codes are never cut, even when "N"+"hoặc" / "P"+"hướng" look like syllables
    assert extract_doc_numbers("Thông tư 50/2024/TT-NHNNhoặc") == ["50/2024/TT-NHNN"]
    assert extract_doc_numbers("Thông tư 50/2024/TT-NHNNáp dụng") == ["50/2024/TT-NHNN"]
    assert extract_doc_numbers("Nghị định 52/2024/NĐ-CPhướng dẫn") == ["52/2024/NĐ-CP"]
    # law numbers are found wherever they appear
    assert extract_doc_numbers("Luật Các tổ chức tín dụng số 47/2010/QH12 quy định") == ["47/2010/QH12"]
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
    idx = {"14/2022/TT-NHNN": [_doc("14/2022/TT-NHNN", 2022)], "07/VBHN-VPQH": [_doc("07/VBHN-VPQH", 2015)]}
    assert match_citation("14/2022/TT-NHNN", "Thông tư 14/2022/TT-NHNN", idx)
    # ID produced by resolving "Luật Giáo dục 2015" through NAMED_LAW_ALIASES
    assert match_citation("07/VBHN-VPQH", "Luật Giáo dục 2015 quy định", idx, from_alias=True)
    # same ID from the Excel column, spelled differently in the answer -> not trusted
    assert match_citation("07/VBHN-VPQH", "Văn bản hợp nhất 07/VBHN - VPQH năm 2013", idx) == []


def test_match_citation_rejects_unwritten_non_alias_id():
    # e.g. an Excel ID the answer spells differently ("07/VBHN - VPQH năm 2013")
    idx = {"07/VBHN-BNV": [_doc("07/VBHN-BNV", 2015)]}
    assert match_citation("07/VBHN-BNV", "Văn bản hợp nhất 07/VBHN - BNV năm 2013", idx) == []


def test_read_corpus_doc_place(tmp_path):
    cases = {
        "a.txt": "ỦY BAN NHÂN DÂN\nTỈNH BÀ RỊA - VŨNG TÀU\n-------\nCỘNG HÒA XÃ HỘI CHỦ NGHĨA VIỆT NAM\nSố: 1/QĐ-UBND",
        "b.txt": "ỦY BAN NHÂN DÂN\nTHÀNH\nPHỐ HỒ CHÍ MINH\n-------\nCỘNG\nHÒA XÃ HỘI CHỦ NGHĨA VIỆT NAM",
        "c.txt": "ỦY BAN NHÂN DÂN\nQUẬN 10\n-------\nCỘNG HÒA XÃ HỘI CHỦ NGHĨA VIỆT NAM",
    }
    places = {}
    for name, text in cases.items():
        (tmp_path / name).write_text(text, encoding="utf-8")
        places[name] = read_corpus_doc(tmp_path / name).place
    assert places == {"a.txt": "BÀ RỊA - VŨNG TÀU", "b.txt": "HỒ CHÍ MINH", "c.txt": "QUẬN 10"}


def test_match_citation_local_issuer_hyphenated_province():
    idx = {"5/2024/QĐ-UBND": [_doc("5/2024/QĐ-UBND", 2024, "BÀ RỊA - VŨNG TÀU")]}
    assert match_citation("5/2024/QĐ-UBND", "Quyết định 5/2024/QĐ-UBND tỉnh Bà Rịa–Vũng Tàu", idx)


def test_match_citation_place_is_a_whole_token():
    idx = {"1/2024/QĐ-UBND": [_doc("1/2024/QĐ-UBND", 2024, "QUẬN 1")]}
    assert match_citation("1/2024/QĐ-UBND", "Quyết định 1/2024/QĐ-UBND của UBND quận 10", idx) == []
    assert match_citation("1/2024/QĐ-UBND", "Quyết định 1/2024/QĐ-UBND của UBND quận 1.", idx)


def test_match_citation_local_issuer_needs_province():
    idx = {"47/2024/QĐ-UBND": [_doc("47/2024/QĐ-UBND", 2024, "BẮC NINH"), _doc("47/2024/QĐ-UBND", 2024, "HÀ NAM")]}
    hits = match_citation("47/2024/QĐ-UBND", "Quyết định 47/2024/QĐ-UBND của UBND tỉnh Hà Nam", idx)
    assert [d.place for d in hits] == ["HÀ NAM"]
    assert match_citation("47/2024/QĐ-UBND", "Quyết định 47/2024/QĐ-UBND", idx) == []


def test_no_regex_features_newer_than_python_310():
    """pyproject allows Python 3.10: possessive quantifiers and atomic groups need 3.11."""
    import re
    from pathlib import Path

    src = Path(__file__).resolve().parents[1] / "src" / "lawrag"
    pattern = re.compile(r"[*+?}]\+|\(\?>")
    offenders = []
    for py in src.rglob("*.py"):
        for no, line in enumerate(py.read_text(encoding="utf-8").splitlines(), 1):
            code = line.split("#", 1)[0]
            if pattern.search(code):
                offenders.append(f"{py.name}:{no}: {line.strip()}")
    assert not offenders, "\n".join(offenders)
