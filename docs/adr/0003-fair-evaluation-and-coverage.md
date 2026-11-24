# ADR-0003: Cố định Mô hình Chấm điểm Cosine và Tập đánh giá phân tầng theo Độ phủ (`covered` / `dev` / `test`)

* **Status**: Accepted
* **Date**: 2026-11-21
* **Author**: Nguyễn Trung Phong

---

## Context

Khi thiết kế quy trình đánh giá khoa học cho dự án, chúng tôi phát hiện hai nguy cơ làm sai lệch kết quả thực nghiệm nếu không kiểm soát chặt:

1. **Sự phụ thuộc của độ đo `Cosine_Similarity` vào mô hình Embedding của hệ thống:**
   Trong `Baseline.ipynb`, hàm chấm điểm `cosine_similarity_score(response, ground_truth, embeddings)` sử dụng trực tiếp đối tượng `embeddings` đang dùng để truy hồi (`keepitreal/vietnamese-sbert`). Nếu ở các thí nghiệm cải tiến (E2–E9), ta đổi mô hình truy hồi sang một mô hình khác (ví dụ `vietnamese-bi-encoder` hoặc `bge-m3` có phân bố góc cosine hẹp hơn hoặc rộng hơn) và truyền mô hình mới đó vào hàm chấm điểm, thì điểm `Cosine_Similarity` sẽ thay đổi do **đổi thước đo** chứ không phải do câu trả lời tốt lên.
2. **Hiện tượng Độ phủ kho văn bản thấp (2,73%) do Lệch phân bố (Distribution Shift):**
   Phân tích EDA trên toàn bộ 16.439 tệp `export_1` và 2.745 câu hỏi `RES.xlsx` cho thấy chỉ có **15 văn bản** (tương ứng **75/2.745 câu hỏi = 2,73%**, sau khi kiểm tra năm và địa phương ban hành bằng `match_citation`) trong `RES` có mặt trong `export_1` (vì 97% câu hỏi `RES` hỏi về các Thông tư Ngân hàng Nhà nước và Luật Các tổ chức tín dụng năm 2024–2025 chưa được crawl vào `export_1`). Nếu chỉ đo `Hit@k` / `MRR@k` trên một mẫu ngẫu nhiên 100 câu (trong đó ~97 câu không hề có văn bản đích trong kho), mọi thuật toán Retrieval đều nhận điểm 0 trên 97 câu đó, làm mờ nhạt sự khác biệt giữa các phương pháp Retrieval.

---

## Decision

1. **Cố định tuyệt đối mô hình chấm điểm `METRIC_EMBEDDING_MODEL = "keepitreal/vietnamese-sbert"`:**
   Trong `src/lawrag/config.py` và `src/lawrag/eval/metrics.py`, lớp `MetricEmbedder` luôn luôn nạp `keepitreal/vietnamese-sbert` để tính độ đo `Cosine_Similarity` giữa câu trả lời sinh ra và đáp án chuẩn cho **mọi thí nghiệm từ E0 đến E9**, bất kể tầng Retrieval bên dưới dùng mô hình embedding nào.
2. **Thiết lập 4 tập đánh giá cố định (`SEED = 42`) trong `src/lawrag/data/res.py`:**
   * **`res_covered.csv` (69 câu):** Các câu hỏi mà văn bản pháp luật được trích dẫn thực sự tồn tại trong 16.439 tệp `export_1` (75 câu), trừ các câu thuộc `test`. Tập này dùng làm **benchmark chuyên biệt cho tầng Truy hồi (Retrieval Ablation E0–E5)** để đo chính xác `Hit@1, Hit@5, Hit@10, MRR@10`.
   * **`res_covered_test.csv` (6 câu):** Các câu có văn bản đích trong kho thuộc `test`; được đóng băng cùng `test` và chỉ dùng cho báo cáo cuối, để không câu nào của `test` tham gia tinh chỉnh.
   * **`res_dev.csv` (100 câu):** Mẫu ngẫu nhiên cố định 100 câu dùng để tinh chỉnh siêu tham số và đánh giá End-to-End QA trong quá trình phát triển (thoả yêu cầu $\ge 100$ câu của đề bài).
   * **`res_test.csv` (200 câu):** Mẫu ngẫu nhiên cố định 200 câu (tách rời hoàn toàn với `dev`), được giữ đóng băng và chỉ chạy một lần duy nhất để báo cáo kết quả cuối cùng, chống hiện tượng quá khớp (overfitting) prompt vào tập kiểm thử.
3. **Đóng băng nhãn và tách code hệ thống khỏi dữ liệu đánh giá:**
   * Nhãn RES (sau làm sạch) và thành phần 4 tập được đóng băng ở `configs/eval_v2.json` (git tag `eval-v2`) trước khi chạy E0; `tests/test_eval_freeze.py` báo lỗi nếu chúng thay đổi. (`eval_v1` bị thay trước E0 do còn sót nhãn cắt cụt.) Sửa nhãn sau khi đã chạy thí nghiệm phải tạo phiên bản mới và chạy lại mọi thí nghiệm.
   * Code hệ thống (`chunking/`, `index/`, `retrieval/`, `generation/`, `app/`) không import `lawrag.data.res` / `lawrag.data.labels` (module chứa `NAMED_LAW_ALIASES`, `LAW_TITLE_VARIANTS`, `match_citation`); chỉ dùng `lawrag.data.corpus`. Bảng tra cứu cho E5 phải tạo từ kho văn bản (`tests/test_system_boundary.py`).
   * Thống kê dùng để ra quyết định thiết kế (độ dài, văn phong đáp án) tính trên các câu không thuộc `test`.

---

## Consequences

### Positive
* **Công bằng khoa học 100% (Apples-to-Apples Comparison):** Mọi mức tăng trên cả 5 độ đo (`Cosine, Jaccard, Token Overlap, BLEU, ROUGE-L`) đều phản ánh sự cải thiện thực chất của câu trả lời.
* **Đánh giá sắc bén ở cả 2 tầng:** Tầng Retrieval được đo trên tập `covered` (nơi câu trả lời đúng thực sự nằm trong kho 16.439 tệp), trong khi tầng End-to-End vẫn được báo cáo minh bạch trên các tập ngẫu nhiên `dev` (100 câu) và `test` (200 câu).

### Negative / Trade-offs
* Khi chạy chấm điểm End-to-End cho một hệ thống dùng embedding truy hồi khác `vietnamese-sbert`, hệ thống cần nạp thêm `vietnamese-sbert` (~500 MB VRAM/RAM) ở bước cuối để tính điểm `Cosine_Similarity`.
