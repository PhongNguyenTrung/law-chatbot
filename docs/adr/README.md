# Architecture Decision Records (ADRs)

Thư mục này lưu trữ các **Hồ sơ Quyết định Kiến trúc (ADRs)** của dự án `law-chatbot` theo chuẩn của Michael Nygard (giống chuẩn được áp dụng trong dự án `CO5151`).

Mỗi bản ghi ADR là một file độc lập ghi lại một quyết định kỹ thuật quan trọng, bối cảnh bài toán từ dữ liệu thực tế (EDA), các phương án đã cân nhắc, và hệ quả (ưu điểm / đánh đổi).

---

## Danh mục Quyết định (Decision Log)

| Mã ADR | Tiêu đề | Trạng thái | Ngày |
|---|---|---|---|
| [ADR-0001](0001-structural-legal-chunking.md) | Chia đoạn văn bản theo cấu trúc Điều/Khoản kèm Contextual Prefix | Accepted | 2026-11-21 |
| [ADR-0002](0002-modular-hybrid-retrieval.md) | Kiến trúc Truy hồi lai mô-đun: FAISS Dense + BM25s (pyvi) + RRF + Cross-Encoder Reranker | Accepted | 2026-11-21 |
| [ADR-0003](0003-fair-evaluation-and-coverage.md) | Cố định Mô hình Chấm điểm Cosine và Tập đánh giá phân tầng theo Độ phủ (`covered` / `dev` / `test`) | Accepted | 2026-11-21 |
| [ADR-0004](0004-instruct-llm-and-legal-prompt.md) | Lựa chọn Instruct LLM `< 4B` (`Qwen2.5-3B-Instruct`), Khuôn mẫu Prompt Pháp lý và Độ dài sinh | Accepted | 2026-11-21 |

---

## Cấu trúc chuẩn của một file ADR

1. **Title & Metadata**: Tên quyết định, trạng thái (`Proposed`, `Accepted`, `Superseded`), ngày và tác giả.
2. **Context (Bối cảnh)**: Vấn đề kỹ thuật hoặc phát hiện từ dữ liệu (EDA) cần giải quyết là gì? Ràng buộc của đề bài ra sao?
3. **Alternatives Considered (Các phương án đã cân nhắc)**: So sánh ưu/nhược điểm của các lựa chọn.
4. **Decision (Quyết định)**: Lựa chọn cuối cùng được đưa vào mã nguồn `src/lawrag/`.
5. **Consequences (Hệ quả)**: Lợi ích đạt được (`Positive`) và chi phí/đánh đổi (`Negative / Trade-offs`).
