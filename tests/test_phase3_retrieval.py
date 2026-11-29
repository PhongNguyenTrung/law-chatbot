"""Unit tests for Phase 3 modules: legal_structure chunker, BM25Index, RRF, DocID boost, reranker & factory."""

from pathlib import Path

import pytest

from lawrag.chunking.fixed_size import Chunk
from lawrag.chunking.legal_structure import (
    clean_legal_text,
    extract_doc_title,
    split_legal_document,
)
from lawrag.eval.runner import retrieve_top_documents
from lawrag.index.bm25 import BM25Index, bm25_dir_for_config, tokenize_vi_legal
from lawrag.index.dense_faiss import index_dir_for_config
from lawrag.retrieval.doc_filter import (
    build_corpus_law_title_map,
    extract_query_doc_hints,
    extract_query_doc_ids,
)
from lawrag.retrieval.hybrid import HybridRetriever, boost_by_doc_id, reciprocal_rank_fusion


def test_clean_legal_text_unwraps_lowercase_and_proper_nouns_but_keeps_headings():
    raw = (
        "THÔNG\nTƯ\n\nQUY ĐỊNH VỀ AN TOÀN\n\n"
        "Căn cứ Nghị định ngày 23\ntháng 10 năm 2020;\n"
        "Điều 1. Phạm vi\nđiều chỉnh\n"
        "1. Thông tư 14/2022/TT\u2011NHNN quy định về người lao\nđộng, hệ thống\nOnline Banking và ngân\nhàng.\n"
        "Điều 2. Đối tượng áp dụng\nNội dung điều hai."
    )
    cleaned = clean_legal_text(raw)
    assert "ngày 23 tháng 10 năm 2020;" in cleaned
    assert "14/2022/TT-NHNN" in cleaned
    assert "người lao động," in cleaned
    assert "hệ thống Online Banking" in cleaned
    assert "ngân hàng." in cleaned
    assert "\nĐiều 1. Phạm vi điều chỉnh" in cleaned
    assert "\nĐiều 2. Đối tượng áp dụng" in cleaned
    # Wrapped doc-type ("THÔNG\nTƯ") must still capture the subject line after a blank line!
    title = extract_doc_title(cleaned)
    assert "THÔNG TƯ" in title and "QUY ĐỊNH VỀ AN TOÀN" in title

    # Year-less doc_id ("595/QĐ-BHXH") gets "(năm 2017)" in prefix; year-bearing ID does not duplicate year.
    pieces_yearless = split_legal_document(raw, doc_id="595/QĐ-BHXH", year=2017, add_prefix=True)
    assert pieces_yearless[0][1].startswith("[Văn bản: 595/QĐ-BHXH (năm 2017) |")
    pieces_with_yr = split_legal_document(raw, doc_id="14/2022/TT-NHNN", year=2022, add_prefix=True)
    assert pieces_with_yr[0][1].startswith("[Văn bản: 14/2022/TT-NHNN |")
    assert "(năm 2022)" not in pieces_with_yr[0][1]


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


def test_preamble_and_unstructured_docs_do_not_repeat_first_line_as_lead():
    preamble_lines = "NGÂN HÀNG NHÀ NƯỚC\n" + "\n".join(f"Căn cứ văn bản số {i} năm 2020 của Chính phủ;" for i in range(25))
    raw = f"{preamble_lines}\nĐiều 1. Phạm vi\nNội dung điều một."
    pieces = split_legal_document(raw, doc_id="14/2022/TT-NHNN", max_words=100, overlap_words=10, add_prefix=False)
    preamble_chunks = [txt for sec, txt in pieces if sec == "Phần mở đầu"]
    assert len(preamble_chunks) >= 2
    assert not preamble_chunks[1].startswith("NGÂN HÀNG NHÀ NƯỚC")


def test_split_long_article_splits_by_clauses_preserving_lead():
    clauses = "\n".join(f"{i}. " + " ".join([f"nội_dung_khoản_{i}"] * 60) for i in range(1, 6))
    raw = f"NGHỊ ĐỊNH\nQUY ĐỊNH THỬ\nĐiều 10. Quy định chi tiết\n{clauses}"
    pieces = split_legal_document(raw, doc_id="73/2024/NĐ-CP", max_words=140, overlap_words=15, add_prefix=True)
    assert len(pieces) >= 3
    assert all("Điều 10. Quy định chi tiết" in txt for _, txt in pieces)
    assert all("73/2024/NĐ-CP" in txt for _, txt in pieces)


def test_tokenize_vi_legal_preserves_prefix_doc_ids_and_dates_with_pyvi():
    sample = "[Văn bản: 14/2022/TT\u2011NHNN | THÔNG TƯ] Căn cứ Thông báo 6150/TB\u2013BLĐTBXH nghỉ lễ 30/4 và 01/5."
    for flag in (True, False):
        toks = tokenize_vi_legal(sample, use_pyvi=flag)
        assert "14/2022/tt-nhnn" in toks
        assert "6150/tb-blđtbxh" in toks
        assert "30/4" in toks
        assert "01/5" in toks
    # Unicode non-breaking hyphen in query must also extract full doc_id in doc_filter:
    assert extract_query_doc_hints("Theo Thông tư 15/2024/TT\u2011NHNN") == {"15/2024/TT-NHNN": 2024}


def test_bm25_index_build_search_and_save_load(tmp_path: Path):
    chunks = [
        Chunk(chunk_id=0, doc_id="6150/TB-BLĐTBXH", filename="6150_TB-BLĐTBXH.txt", text="[Văn bản: 6150/TB-BLĐTBXH] Lịch nghỉ lễ 30/4 và 1/5 năm 2025 được nghỉ 5 ngày liên tục."),
        Chunk(chunk_id=1, doc_id="14/2022/TT-NHNN", filename="14_2022_TT-NHNN.txt", text="[Văn bản: 14/2022/TT-NHNN] Quy định về thanh toán và giao dịch ngoại hối của ngân hàng thương mại."),
        Chunk(chunk_id=2, doc_id="45/2019/QH14", filename="45_2019_QH14.txt", text="[Văn bản: 45/2019/QH14] Bộ luật Lao động quy định tiền lương làm thêm giờ vào ngày lễ."),
    ]
    idx = BM25Index(use_pyvi=True).build(chunks, index_dir=tmp_path / "bm25")
    # Must match 14/2022/TT-NHNN inside `[Văn bản: 14/2022/TT-NHNN]` even when pyvi is active!
    hits_id = idx.search("Theo Thông tư 14/2022/TT-NHNN", top_k=2)
    assert hits_id and hits_id[0][0].doc_id == "14/2022/TT-NHNN"

    reloaded = BM25Index.load(tmp_path / "bm25")
    hits2 = reloaded.search("làm thêm giờ tiền lương", top_k=2)
    assert hits2 and hits2[0][0].doc_id == "45/2019/QH14"


def test_rrf_fusion_and_year_verified_doc_id_boost():
    c0 = Chunk(chunk_id=0, doc_id="14/2022/TT-NHNN", filename="14_2022_TT-NHNN.txt", text="A", year=2022)
    c1 = Chunk(chunk_id=1, doc_id="6150/TB-BLĐTBXH", filename="6150_TB-BLĐTBXH.txt", text="B", year=2024)
    c2 = Chunk(chunk_id=2, doc_id="145/QĐ-TTG", filename="145_QĐ-TTg.txt", text="Quyết định năm 2016", year=2016)

    dense_list = [(c0, 0.9), (c1, 0.8)]
    bm25_list = [(c1, 12.0), (c2, 8.0)]
    fused = reciprocal_rank_fusion([dense_list, bm25_list], weights=[1.0, 1.0], rrf_k=60, top_k=5)
    assert fused[0][0].chunk_id == 1

    # Query asks for 145/QĐ-TTg năm 2024, but c2 is year=2016 -> MUST NOT boost c2!
    hints_wrong_yr = extract_query_doc_hints("Theo Quyết định 145/QĐ-TTg năm 2024")
    assert hints_wrong_yr == {"145/QĐ-TTG": 2024}
    not_boosted = boost_by_doc_id(fused, query_doc_ids=hints_wrong_yr, boost_value=0.05)
    assert not_boosted[0][0].chunk_id == 1

    # Query asks for 145/QĐ-TTg năm 2016 -> c2 year matches -> boosted to #1!
    hints_right_yr = extract_query_doc_hints("Theo Quyết định 145/QĐ-TTg năm 2016")
    boosted = boost_by_doc_id(fused, query_doc_ids=hints_right_yr, boost_value=0.05)
    assert boosted[0][0].doc_id == "145/QĐ-TTG"


def test_doc_boost_injects_lexically_relevant_article_not_preamble():
    c_other = Chunk(chunk_id=0, doc_id="01/QĐ-UBND", filename="01.txt", text="Quyết định giao đất", year=2020)
    law_chunks = [
        Chunk(chunk_id=i + 1, doc_id="45/2019/QH14", filename="45.txt", text=f"Phần mở đầu căn cứ {i}", year=2019)
        for i in range(6)
    ] + [
        Chunk(
            chunk_id=100,
            doc_id="45/2019/QH14",
            filename="45.txt",
            text="Điều 112. Nghỉ lễ, tết: Người lao động được nghỉ làm việc hưởng nguyên lương dịp Quốc khánh",
            year=2019,
        )
    ]
    extra = {"45/2019/QH14": law_chunks}
    out = boost_by_doc_id(
        [(c_other, 0.02)],
        query_doc_ids={"45/2019/QH14": 2019},
        boost_value=0.03,
        extra_chunks_by_doc=extra,
        max_extra_per_doc=2,
        query_text="Theo Bộ luật Lao động 2019 người lao động được nghỉ lễ Quốc khánh mấy ngày?",
    )
    injected_ids = [c.chunk_id for c, _ in out]
    assert 100 in injected_ids


def test_hybrid_retriever_prefix_invariance_and_single_rerank_under_overfetch():
    # Create 15 chunks: first 8 belong to the same doc "45/2019/QH14" so retrieve_top_documents
    # must escalate k=10 -> k=40 to reach 5 unique documents.
    chunks = [
        Chunk(chunk_id=i, doc_id="45/2019/QH14", filename="45.txt", text=f"lao động điều {i}", year=2019)
        for i in range(8)
    ] + [
        Chunk(chunk_id=8 + j, doc_id=f"{j + 1}/2020/TT-BNV", filename=f"{j}.txt", text=f"lao động thông tư {j}", year=2020)
        for j in range(6)
    ]
    bm25 = BM25Index(use_pyvi=False).build(chunks)

    rerank_calls = []

    class _CountingReranker:
        def rerank(self, query: str, cands: list[Chunk], top_k: int = 5):
            rerank_calls.append(len(cands))
            # Reverse order of candidates to verify head order is preserved verbatim
            rev = list(reversed(cands))
            return [(c, float(10.0 - idx)) for idx, c in enumerate(rev[:top_k])]

    hr = HybridRetriever(
        bm25_index=bm25,
        reranker=_CountingReranker(),
        dense_weight=0.0,
        bm25_weight=1.0,
        candidate_k=6,
    )
    top5_e2e = [c.chunk_id for c, _ in hr.retrieve("lao động", top_k=5)]
    overfetched = retrieve_top_documents(
        hr.retrieve,
        question="lao động",
        n_docs=5,
        targets=["45/2019/QH14"],
        qa_text="lao động",
        alias_ids=["45/2019/QH14"],
    )
    # 1) Reranker was called ONLY ONCE on `candidate_k=6` chunks despite escalating k in retrieve_top_documents!
    assert rerank_calls == [6]
    # 2) Exact prefix invariance: first 5 chunks of overfetched list match top5_e2e 100%!
    assert [c.chunk_id for c in overfetched[:5]] == top5_e2e


def test_corpus_law_title_map_and_dir_helpers(tmp_path: Path):
    cdir = tmp_path / "corpus"
    cdir.mkdir()
    (cdir / "45_2019_QH14.txt").write_text(
        "QUỐC HỘI\nSố: 45/2019/QH14\nHà Nội, ngày 20 tháng 11 năm 2019\n\nBỘ LUẬT\nLAO ĐỘNG\nĐiều 1. Phạm vi",
        encoding="utf-8",
    )
    (cdir / "35_2002_QH10.txt").write_text(
        "QUỐC HỘI\nHà Nội, ngày 02 tháng 4 năm 2002\n\nLUẬT\nCỦA QUỐC HỘI SỐ 35/2002/QH10 NGÀY 02 THÁNG 4 NĂM 2002\nVỀ SỬA ĐỔI, BỔ SUNG MỘT SỐ ĐIỀU CỦA BỘ LUẬT LAO ĐỘNG\nĐiều 1.",
        encoding="utf-8",
    )
    tmap = build_corpus_law_title_map(str(cdir.resolve()))
    assert tmap.get("bộ luật lao động 2019") == "45/2019/QH14"
    assert not any("của quốc hội số" in k for k in tmap)
    assert tmap.get("luật về sửa đổi, bổ sung một số điều của bộ luật lao động 2002") == "35/2002/QH10"
    assert "45/2019/QH14" in extract_query_doc_ids("Theo Bộ luật Lao động 2019 ngày nghỉ lễ là bao nhiêu?", corpus_dir=cdir)
    # Word-boundary check: "20190" must not match "2019"
    assert "45/2019/QH14" not in extract_query_doc_ids("Theo Bộ luật Lao động 20190", corpus_dir=cdir)

    cfg_a = {
        "chunking": {"method": "legal_structure", "max_words": 200, "overlap_words": 25, "add_prefix": True},
        "retrieval": {"embedding_model": "bkai-foundation-models/vietnamese-bi-encoder", "metric": "ip", "normalize_embeddings": True, "word_segment_dense": False, "bm25_k1": 1.5, "bm25_b": 0.75, "bm25_use_pyvi": True},
    }
    cfg_b = {
        "chunking": {"method": "legal_structure", "max_words": 200, "overlap_words": 25, "add_prefix": True},
        "retrieval": {"embedding_model": "bkai-foundation-models/vietnamese-bi-encoder", "metric": "ip", "normalize_embeddings": True, "word_segment_dense": True, "bm25_k1": 1.2, "bm25_b": 0.75, "bm25_use_pyvi": True},
    }
    assert index_dir_for_config(cfg_a, tmp_path) != index_dir_for_config(cfg_b, tmp_path)
    assert bm25_dir_for_config(cfg_a, tmp_path) != bm25_dir_for_config(cfg_b, tmp_path)


def test_hybrid_stage1_fetches_wider_branch_pool_and_l2_scores_are_monotonic():
    import numpy as np
    from lawrag.index.dense_faiss import DenseFaissIndex

    branch_ks: list[int] = []

    class _FakeIndex:
        chunks = [Chunk(chunk_id=i, doc_id=f"{i}/QĐ", filename=f"{i}.txt", text=f"c{i}") for i in range(5)]

        def search(self, _q: str, top_k: int = 5):
            branch_ks.append(top_k)
            return [(c, float(5 - idx)) for idx, c in enumerate(self.chunks[:top_k])]

    hr = HybridRetriever(dense_index=_FakeIndex(), bm25_index=_FakeIndex(), candidate_k=50)
    out = hr.retrieve("test", top_k=5)
    assert len(out) == 5
    # Per ADR-0002, fusing 2 branches fetches >= 100 per branch before RRF top-50 truncation
    assert branch_ks == [100, 100]

    # Verify DenseFaissIndex with metric="l2" negates squared distances so higher score = closer match
    class _FakeFaissL2:
        def search(self, _qvec, _k):
            return np.array([[2.5, 9.0]], dtype=np.float32), np.array([[0, 1]], dtype=np.int64)

    dfi = DenseFaissIndex(metric="l2")
    dfi.index = _FakeFaissL2()
    dfi.chunks = [Chunk(chunk_id=0, doc_id="A", filename="a.txt", text="a"), Chunk(chunk_id=1, doc_id="B", filename="b.txt", text="b")]
    dfi.encode_texts = lambda texts, batch_size=1, show_progress=False: np.zeros((len(texts), 4), dtype=np.float32)  # type: ignore[assignment]
    res = dfi.search("q", top_k=2)
    assert res[0][1] == pytest.approx(-2.5) and res[1][1] == pytest.approx(-9.0)
    assert res[0][1] > res[1][1]


def test_bm25_shared_chunks_load_skips_jsonl_read(tmp_path: Path):
    chunks = [
        Chunk(chunk_id=0, doc_id="14/2022/TT-NHNN", filename="a.txt", text="Thông tư 14/2022/TT-NHNN ngân hàng"),
        Chunk(chunk_id=1, doc_id="45/2019/QH14", filename="b.txt", text="Bộ luật Lao động 45/2019/QH14"),
    ]
    idx = BM25Index(use_pyvi=False).build(chunks, index_dir=tmp_path / "bm25")
    expected = idx.search("14/2022/TT-NHNN", top_k=2)

    # Remove chunks.jsonl on disk to prove shared_chunks avoids reading it from Drive FUSE
    (tmp_path / "bm25" / "chunks.jsonl").unlink()
    reloaded = BM25Index.load(tmp_path / "bm25", shared_chunks=chunks)
    got = reloaded.search("14/2022/TT-NHNN", top_k=2)
    assert [(c.chunk_id, round(s, 6)) for c, s in got] == [(c.chunk_id, round(s, 6)) for c, s in expected]
    assert reloaded.chunks[0] is chunks[0]

