# ADR-0002: Kiến trúc Truy hồi lai mô-đun: FAISS Dense + BM25s (pyvi) + RRF + Cross-Encoder Reranker

* **Status**: Accepted
* **Date**: 2026-11-21
* **Author**: Nguyễn Trung Phong

---

## Context

Đề bài (`RAG_Assignment.pdf`, Mục 1 & Mục 4) yêu cầu khám phá và áp dụng các kỹ thuật:
* *"Choice and tuning of embeddings for better semantic search."*
* *"Design and optimization of retrieval methods (e.g., vector-based retrieval, hybrid retrieval)."*
* *"Methods to select, rank, or filter retrieved passages to improve answer relevance."*

Đồng thời, hệ thống phải chạy thực nghiệm và Demo (2,0 điểm) trên **Google Colab** (nơi dữ liệu bền vững lưu trên Google Drive FUSE mount và không có Docker daemon để chạy các container dịch vụ nặng).

Trong miền pháp luật tiếng Việt, truy vấn của người dùng có tính chất kép:
1. **Truy vấn định danh / từ khoá cứng:** Chứa số hiệu văn bản (`50/2024/TT-NHNN`, `6150/TB-BLĐTBXH`), số Điều/Khoản, hoặc thuật ngữ chuyên ngành (`Soft OTP`, `Straight Through Processing`). Dense vector đơn lẻ thường làm nhoè các con số định danh này.
2. **Truy vấn ngữ nghĩa / tình huống:** Người dùng mô tả tình huống bằng từ ngữ đời thường khác với thuật ngữ lập pháp trong luật. Sparse search (BM25) đơn lẻ thất bại khi khác từ vựng.

---

## Alternatives Considered

1. **Chỉ dùng Dense Vector Search (FAISS như Baseline, chỉ đổi mô hình Embedding):**
   * *Ưu điểm:* Đơn giản.
   * *Nhược điểm:* Vẫn yếu khi câu hỏi hỏi đích danh số hiệu văn bản hoặc thuật ngữ hiếm.
2. **Dùng Client-Server Vector/Graph DB (Qdrant + Neo4j như dự án `CO5151`):**
   * *Ưu điểm:* Mạnh cho bài toán kiểm tra hiệu lực thời gian và chuỗi văn bản sửa đổi khi có metadata Bộ Tư pháp.
   * *Nhược điểm:* Quá nặng so với phạm vi *"Building a Simple Law Chatbot"*; kho `export_1` không có metadata trạng thái hiệu lực `.meta.json`; chạy nhiều file nhỏ của SQLite/RocksDB qua Google Drive trên Colab gây nghẽn I/O và rủi ro lỗi kết nối khi giảng viên chấm Demo.
3. **Kiến trúc Hybrid mô-đun trong bộ nhớ (`FAISS` + `bm25s` với `pyvi` + `RRF` + `Cross-Encoder Reranker`) (Được chọn):**
   * *Ưu điểm:* Đáp ứng trọn vẹn cả 3 yêu cầu kỹ thuật của đề bài; đóng gói thành vài file tĩnh nạp từ Google Drive vào RAM Colab trong 1–2 giây; cho phép bật/tắt từng thành phần để làm bảng Ablation Study chuẩn mực.

---

## Decision

Chúng tôi áp dụng kiến trúc truy hồi hai giai đoạn (Two-Stage Modular Hybrid Retrieval):

```text
                       ┌──> [1] Dense Index (FAISS)        ──> Top-100 (chunk_id, dense_rank) ─┐
Câu hỏi (Query) ───────┼──> [2] Sparse Index (BM25s + pyvi)──> Top-100 (chunk_id, bm25_rank)  ─┼──> RRF Fusion + DocID Boost ──> Top-50 ──> Cross-Encoder Reranker ──> Top-k
                       └──> [3] Regex trích Số hiệu VBPL   ──> Ưu tiên chunk khớp doc_id      ─┘
```

1. **Giai đoạn 1 — Truy hồi ứng viên diện rộng (Hybrid Candidate Generation):**
   * **Nhánh Dense (`src/lawrag/index/dense_faiss.py`):** Sử dụng `FAISS` (`IndexFlatIP` / `IndexFlatL2`) tìm kiếm chính xác 100% (Exact KNN) với các mô hình embedding tiếng Việt (`keepitreal/vietnamese-sbert`, `bkai-foundation-models/vietnamese-bi-encoder`, `BAAI/bge-m3`).
   * **Nhánh Sparse (`src/lawrag/index/bm25.py`):** Sử dụng thư viện `bm25s` kết hợp bộ tách từ ghép tiếng Việt `pyvi.ViTokenizer` và bảo toàn token số hiệu văn bản.
   * **Hợp nhất thứ hạng (`src/lawrag/retrieval/hybrid.py`):** Kết hợp danh sách ứng viên từ Dense và Sparse qua công thức **Weighted Reciprocal Rank Fusion (RRF)** với hằng số $k_0 = 60$, kèm điểm thưởng (Metadata Boost) cho các chunk có `doc_id` trùng với số hiệu văn bản trích xuất được từ câu hỏi.
2. **Giai đoạn 2 — Xếp hạng lại tinh vi (Cross-Encoder Reranking, `src/lawrag/retrieval/rerank.py`):**
   * Đưa Top-50 ứng viên từ bước RRF qua mô hình **Cross-Encoder** (như `BAAI/bge-reranker-v2-m3` hoặc `AITeamVN/Vietnamese_Reranker`) để chấm điểm tương tác từ-đối-từ giữa câu hỏi và đoạn văn, chọn ra Top-$k$ ($k=5$) đoạn tốt nhất đưa vào LLM.

---

## Consequences

### Positive
* **Tối ưu cho cả từ khoá pháp lý lẫn ngữ nghĩa:** Khắc phục triệt để điểm mù của từng phương pháp đơn lẻ.
* **Tốc độ cao & Tương thích hoàn hảo với Colab/Drive:** Chỉ mục FAISS và BM25 lưu dưới dạng mảng số nén nhị phân, nạp trong vài giây và chạy không cần server ngoài.
* **Minh bạch thực nghiệm (Ablation-ready):** Dễ dàng tách riêng kết quả của E1 (Chunking), E2 (Embedding), E3 (Hybrid RRF), E4 (Reranker) và E5 (DocID Boost) trên cùng tập dữ liệu.

### Negative / Trade-offs
* Thêm bước Cross-Encoder Reranker trên Top-50 ứng viên làm tăng thời gian suy luận thêm ~0,1–0,2 giây/câu hỏi trên GPU L4 (hoàn toàn chấp nhận được cho tập đánh giá 100–200 câu và ứng dụng Demo).
