"""Unit tests for Phase 3 modules: legal_structure chunker, BM25Index, RRF, DocID boost, and factory."""

from pathlib import Path

import pytest

from lawrag.chunking.fixed_size import Chunk
from lawrag.chunking.legal_structure import (
    clean_legal_text,
    extract_doc_title,
    split_legal_document,
)
from lawrag.index.bm25 import BM25Index, tokenize_vi_legal
from lawrag.retrieval.doc_filter import build_corpus_law_title_map, extract_query_doc_ids
from lawrag.retrieval.hybrid import HybridRetriever, boost_by_doc_id, reciprocal_rank_fusion


def test_clean_legal_text_unwraps_mid_sentence_breaks_but_keeps_headings():
    raw = (
        "THÔNG TƯ\nQUY ĐỊNH VỀ AN TOÀN\n\n"
        "Điều 1. Phạm vi\nđiều chỉnh\n"
        "1. Thông tư này quy định về người lao\nđộng và ngân\nhàng.\n"
        "Điều 2. Đối tượng áp dụng\nNội dung điều hai."
    )
    cleaned = clean_legal_text(raw)
    assert "người lao động" in cleaned
    assert "ngân hàng." in cleaned
    assert "\nĐiều 1." in cleaned
    assert "\nĐiều 2." in cleaned


def test_extract_doc_title_and_split_legal_document():
    raw = (
        "NGÂN HÀNG NHÀ NƯỚC VIỆT NAM\nSố: 14/2022/TT-NHNN\n\n"
        "THÔNG TƯ\nQUY ĐỊNH VỀ GIAO DỊCH ĐIỆN TỬ\n"
        "Căn cứ Luật Ngân hàng Nhà nước;\n\n"
        "Chương I\nQUY ĐỊNH CHUNG\n"
        "Điều 1. Phạm vi điều chỉnh\n1. Quy định về giao dịch thanh toán điện tử.\n"
        "Điều 2. Đối tượng áp dụng\n1. Ngân hàng thương mại và tổ chức tín dụng.\n"
    )
    cleaned = clean_legal_text(raw)
    title = extract_doc_title(cleaned)
    assert "THÔNG TƯ" in title and "GIAO DỊCH ĐIỆN TỬ" in title

    pieces = split_legal_document(raw, doc_id="14/2022/TT-NHNN", max_words=200, add_prefix=True)
    sections = [sec for sec, _ in pieces]
    assert any("Điều 1" in s for s in sections)
    assert any("Điều 2" in s for s in sections)
    assert all("14/2022/TT-NHNN" in txt for _, txt in pieces)


def test_split_long_article_splits_by_clauses_preserving_lead():
    clauses = "\n".join(f"{i}. " + " ".join([f"nội_dung_khoản_{i}"] * 60) for i in range(1, 6))
    raw = f"NGHỊ ĐỊNH\nQUY ĐỊNH THỬ\nĐiều 10. Quy định chi tiết\n{clauses}"
    pieces = split_legal_document(raw, doc_id="73/2024/NĐ-CP", max_words=140, overlap_words=15, add_prefix=True)
    assert len(pieces) >= 3
    assert all("Điều 10. Quy định chi tiết" in txt for _, txt in pieces)
    assert all("73/2024/NĐ-CP" in txt for _, txt in pieces)


def test_tokenize_vi_legal_preserves_doc_numbers():
    toks = tokenize_vi_legal("Theo Thông tư 14/2022/TT-NHNN và Thông báo 6150/TB-BLĐTBXH quy định Soft OTP", use_pyvi=False)
    assert "14/2022/tt-nhnn" in toks
    assert "6150/tb-blđtbxh" in toks
    assert "otp" in toks


def test_bm25_index_build_search_and_save_load(tmp_path: Path):
    chunks = [
        Chunk(chunk_id=0, doc_id="6150/TB-BLĐTBXH", filename="6150_TB-BLĐTBXH.txt", text="[Văn bản: 6150/TB-BLĐTBXH] Lịch nghỉ lễ 30/4 và 1/5 năm 2025 được nghỉ 5 ngày liên tục."),
        Chunk(chunk_id=1, doc_id="14/2022/TT-NHNN", filename="14_2022_TT-NHNN.txt", text="[Văn bản: 14/2022/TT-NHNN] Quy định về thanh toán và giao dịch ngoại hối của ngân hàng thương mại."),
        Chunk(chunk_id=2, doc_id="45/2019/QH14", filename="45_2019_QH14.txt", text="[Văn bản: 45/2019/QH14] Bộ luật Lao động quy định tiền lương làm thêm giờ vào ngày lễ."),
    ]
    idx = BM25Index(use_pyvi=False).build(chunks, index_dir=tmp_path / "bm25")
    hits = idx.search("Thông báo 6150/TB-BLĐTBXH lịch nghỉ lễ 30/4", top_k=2)
    assert hits and hits[0][0].doc_id == "6150/TB-BLĐTBXH"

    reloaded = BM25Index.load(tmp_path / "bm25")
    hits2 = reloaded.search("làm thêm giờ tiền lương", top_k=2)
    assert hits2 and hits2[0][0].doc_id == "45/2019/QH14"


def test_rrf_fusion_and_doc_id_boost():
    c0 = Chunk(chunk_id=0, doc_id="14/2022/TT-NHNN", filename="14_2022_TT-NHNN.txt", text="A")
    c1 = Chunk(chunk_id=1, doc_id="6150/TB-BLĐTBXH", filename="6150_TB-BLĐTBXH.txt", text="B")
    c2 = Chunk(chunk_id=2, doc_id="73/2024/NĐ-CP", filename="73_2024_NĐ-CP.txt", text="C")

    dense_list = [(c0, 0.9), (c1, 0.8)]
    bm25_list = [(c1, 12.0), (c2, 8.0)]
    fused = reciprocal_rank_fusion([dense_list, bm25_list], weights=[1.0, 1.0], rrf_k=60, top_k=5)
    # c1 appears in both lists -> must rank #1
    assert fused[0][0].chunk_id == 1

    # Boost c2 by doc_id -> must jump to #1
    boosted = boost_by_doc_id(fused, query_doc_ids={"73/2024/NĐ-CP"}, boost_value=0.05)
    assert boosted[0][0].doc_id == "73/2024/NĐ-CP"


def test_corpus_law_title_map_and_hybrid_retriever(tmp_path: Path):
    cdir = tmp_path / "corpus"
    cdir.mkdir()
    (cdir / "45_2019_QH14.txt").write_text(
        "QUỐC HỘI\nSố: 45/2019/QH14\nHà Nội, ngày 20 tháng 11 năm 2019\n\nBỘ LUẬT\nLAO ĐỘNG\nĐiều 1. Phạm vi",
        encoding="utf-8",
    )
    tmap = build_corpus_law_title_map(str(cdir.resolve()))
    assert tmap.get("bộ luật lao động 2019") == "45/2019/QH14"
    assert "45/2019/QH14" in extract_query_doc_ids("Theo Bộ luật Lao động 2019 ngày nghỉ lễ là bao nhiêu?", corpus_dir=cdir)

    chunks = [
        Chunk(chunk_id=0, doc_id="01/QĐ-UBND", filename="01_QĐ-UBND.txt", text="Quyết định khác về xây dựng."),
        Chunk(chunk_id=1, doc_id="45/2019/QH14", filename="45_2019_QH14.txt", text="[Văn bản: 45/2019/QH14] Điều 112 nghỉ lễ tết."),
    ]
    bm25 = BM25Index(use_pyvi=False).build(chunks)
    hr = HybridRetriever(bm25_index=bm25, dense_weight=0.0, bm25_weight=1.0, doc_boost=0.05, corpus_dir=cdir)
    res = hr.retrieve("Theo Bộ luật Lao động 2019 quy định nghỉ lễ", top_k=2)
    assert res and res[0][0].doc_id == "45/2019/QH14"
