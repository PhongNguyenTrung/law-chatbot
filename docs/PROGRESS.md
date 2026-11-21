# Bảng theo dõi tiến độ & Thực nghiệm (Project Tracker)

Tài liệu này là nơi cập nhật trực tiếp tiến độ từng ngày, trạng thái các giai đoạn và sổ nhật ký kết quả thực nghiệm (Ablation Log). Bạn có thể mở file này trên IDE hoặc GitHub để theo dõi toàn bộ dự án.

> Kế hoạch chi tiết & kiến trúc xem tại: [`docs/PLAN.md`](PLAN.md)

---

## 1. Checklist Tiến độ theo Giai đoạn

### Giai đoạn 0 — Chuẩn bị môi trường & dữ liệu (21/11) ✅
- [x] Khung package chuẩn `src/lawrag` (`pyproject.toml`, editable install)
- [x] Quản lý đường dẫn tự động nhận diện Local vs Colab (`lawrag/config.py`)
- [x] Port nguyên văn 5 metrics của Baseline + 8 unit tests (`lawrag/eval/metrics.py`)
- [x] Tải `Dataset.zip` (16.439 văn bản) về local `data/raw/export_1`
- [x] Chia tập đánh giá cố định với `SEED = 42`: `dev = 100`, `test = 200` (`data/processed/res_{dev,test}.csv`)
- [x] Notebook khởi tạo Colab (`notebooks/00_colab_setup.ipynb`)
- [x] Khung báo cáo LaTeX tiếng Việt biên dịch bằng `tectonic` (`report/main.tex`)
- [x] Quy chuẩn dự án nghiên cứu ML (`docs/PLAN.md`, `docs/PROGRESS.md`, `AGENTS.md`, `configs/`, `seed.py`)

### Giai đoạn 1 — Khám phá dữ liệu (EDA - 1.0 điểm báo cáo) (21/11) ✅
- [x] Thống kê kho văn bản (16.439 file): trung bình 4.188 từ (trung vị 2.578 từ, max 174.697 từ); 76,44% có cấu trúc "Điều" (87.578 Điều), 81,03% có Khoản; 96,80% bị ngắt dòng cứng giữa câu; 53,5% là Quyết định (QĐ).
- [x] Thống kê bộ câu hỏi RES (2.745 cặp QA): câu hỏi trung bình 30,6 từ; đáp án rất dài (trung bình 350,9 từ, trung vị 308 từ, 78,91% > 200 từ); 92,24% trích dẫn Điều, 64,55% mở đầu bằng "Căn cứ/Theo...".
- [x] Khôi phục nhãn văn bản cho 645/772 câu bị ghi "Không trích xuất được" (ánh xạ tên Luật Quốc hội sang số hiệu), nâng số câu có nhãn lên 2.618/2.745 (95,37%).
- [x] Phân tích **Độ phủ (Corpus Coverage) & Lệch phân bố**: Phát hiện chỉ có **18 văn bản** (tương ứng **79 câu hỏi**, 2,88% RES) thực sự tồn tại trong 16.439 file `export_1`; phần lớn RES hỏi về Thông tư NHNN & Luật TCTD 2024–2025 chưa có trong `export_1`. Đã trích xuất tập `res_covered.csv` (79 câu) làm benchmark chuyên biệt cho Retrieval.
- [x] Xuất 3 biểu đồ PDF vào `report/figures/` và hoàn thành mục 2 của báo cáo (`report/sections/02_du_lieu.tex`).

### Giai đoạn 2 — Tái lập Baseline & Khung đánh giá (21/11) ✅ (Code & Report sẵn sàng; chờ chạy GPU trên Colab)
- [x] Cài đặt module đánh giá truy hồi (`lawrag/eval/retrieval_metrics.py`: Hit@1, Hit@5, Hit@10, MRR@10, Recall@k theo số hiệu văn bản chuẩn hoá).
- [x] Cài đặt bộ chia đoạn Baseline (`lawrag/chunking/fixed_size.py`: ~176k chunks, gắn metadata `doc_id` và `filename`, chạy mất 17 giây thay vì 2 phút 30 giây của LangChain).
- [x] Cài đặt FAISS Dense Index tối ưu (`lawrag/index/dense_faiss.py`: chỉ embed 1 lần thay vì lặp 2 lần như `Baseline.ipynb`, hỗ trợ lưu shard checkpoint `.npy` lên Drive để tự động resume).
- [x] Cài đặt LLM wrapper & Prompt (`lawrag/generation/llm.py`, `prompts.py`) và phát hiện lỗi rò rỉ prompt của Baseline (`return_full_text=True`); tách thành 2 cấu hình `configs/e0_baseline.yaml` và `configs/e0b_baseline_clean.yaml`.
- [x] Cài đặt runner lưu log chuẩn hóa kèm checkpoint từng câu hỏi & git commit (`lawrag/eval/runner.py`, `scripts/build_index.py`, `scripts/run_eval.py`).
- [x] Tạo notebook Colab [`notebooks/02_baseline_repro.ipynb`](../notebooks/02_baseline_repro.ipynb) và viết hoàn chỉnh Mục 3 của báo cáo LaTeX (`report/sections/03_baseline.tex`).
- [ ] Chạy [`notebooks/02_baseline_repro.ipynb`](../notebooks/02_baseline_repro.ipynb) trên Colab GPU L4 để điền số thực nghiệm E0 & E0b vào bảng dưới.

### Giai đoạn 3 — Cải thiện Retrieval (23/11 – 24/11) ⏳
- [ ] **E1**: Làm sạch văn bản (nối dòng bị ngắt cứng), trích xuất metadata số hiệu văn bản từ tên file/nội dung, chia đoạn theo cấu trúc **Điều / Khoản** kèm prefix tiêu đề văn bản.
- [ ] **E2**: Thử nghiệm & so sánh các mô hình Embedding tiếng Việt (`vietnamese-sbert`, `bkai-foundation-models/vietnamese-bi-encoder`, `BAAI/bge-m3`).
- [ ] **E3**: Truy hồi lai (Hybrid Search) kết hợp **BM25** (tách từ tiếng Việt) + **Dense Vector** qua Reciprocal Rank Fusion (RRF).
- [ ] **E4**: Xếp hạng lại (Cross-Encoder Reranker) từ top-50 xuống top-$k$.
- [ ] **E5**: Nhận diện số hiệu văn bản trong câu hỏi để lọc/ưu tiên (Metadata Filtering / Boosting).

### Giai đoạn 4 — Cải thiện Generation & Tích hợp ngữ cảnh (25/11 – 26/11) ⏳
- [ ] **E6**: Thay LLM base (`Qwen1.5-1.8B`) bằng Instruct LLM < 4B (`Qwen2.5-3B-Instruct`), dùng đúng chat template và tách bỏ phần prompt khỏi câu trả lời.
- [ ] **E7**: Thiết kế Prompt theo văn phong pháp lý chuẩn của RES (*"Căn cứ tại ... quy định như sau:"*).
- [ ] **E8**: Tinh chỉnh `max_new_tokens` (512–1024) để tránh phạt độ dài (BLEU brevity penalty & ROUGE-L recall).
- [ ] **E9**: Sắp xếp & định dạng ngữ cảnh kèm nhãn nguồn `[Văn bản X - Điều Y]`.
- [ ] Chạy đánh giá chốt trên tập **Test (200 câu)** cho E0 và cấu hình tốt nhất.

### Giai đoạn 5 — Demo (2.0 điểm) (27/11) ⏳
- [ ] Ứng dụng giao diện **Gradio** (`app/gradio_app.py`) hiển thị câu trả lời, căn cứ pháp lý và các đoạn văn bản truy hồi được.
- [ ] Notebook Demo chạy 1-click trên Colab.

### Giai đoạn 6 — Hoàn thiện Báo cáo LaTeX (5.0 điểm) (28/11 – 29/11) ⏳
- [ ] Script tự động xuất bảng LaTeX từ `results/*.csv` (`scripts/make_tables.py`).
- [ ] Viết đầy đủ các mục Phương pháp, Thực nghiệm, Phân tích lỗi và Hướng dẫn chạy.
- [ ] Kiểm tra chéo toàn bộ số liệu và đóng gói nộp bài trước **29/11 23:59**.

---

## 2. Sổ nhật ký Thực nghiệm — Truy hồi (Retrieval Ablation trên `covered` = 79 câu có văn bản trong kho & `dev` = 100 câu)

| Mã TN | Cấu hình (`configs/`) | Chunking | Retriever / Embedding | Reranker | Hit@1 | Hit@5 | Hit@10 | MRR@10 | Ghi chú |
|---|---|---|---|---|---:|---:|---:|---:|---|
| **E0** | `e0_baseline.yaml` | 2000 ký tự, lower | `vietnamese-sbert` (top-5) | — | — | — | — | — | Baseline gốc |
| **E1** | `e1_legal_chunk.yaml` | Theo Điều/Khoản + prefix | `vietnamese-sbert` | — | — | — | — | — | Giữ cấu trúc & chữ hoa |
| **E2a** | `e2_bkai.yaml` | Theo Điều/Khoản + prefix | `vietnamese-bi-encoder` | — | — | — | — | — | Đổi embedding |
| **E2b** | `e2_bgem3.yaml` | Theo Điều/Khoản + prefix | `bge-m3` | — | — | — | — | — | Đổi embedding |
| **E3** | `e3_hybrid.yaml` | Theo Điều/Khoản + prefix | BM25 + Dense (RRF) | — | — | — | — | — | Truy hồi lai |
| **E4** | `e4_rerank.yaml` | Theo Điều/Khoản + prefix | BM25 + Dense (RRF) | Cross-Encoder | — | — | — | — | Rerank top-50 → top-5 |
| **E5** | `e5_doc_boost.yaml` | Theo Điều/Khoản + prefix | Hybrid + Boost số hiệu VB | Cross-Encoder | — | — | — | — | Ưu tiên số hiệu khớp câu hỏi |

---

## 3. Sổ nhật ký Thực nghiệm — Sinh câu trả lời (End-to-End QA trên `dev` 100 câu & `test` 200 câu)

> **Lưu ý:** Cột `Cosine` luôn tính bằng mô hình cố định `keepitreal/vietnamese-sbert` để đảm bảo công bằng tuyệt đối với Baseline.

| Mã TN | Tập | Retrieval | LLM (< 4B) | Prompt / Max tokens | Cosine | Jaccard | Overlap | BLEU | ROUGE-L |
|---|---|---|---|---|---:|---:|---:|---:|---:|
| **E0** | dev (100) | Baseline | `Qwen1.5-1.8B` | Baseline / 256 | — | — | — | — | — |
| **E6** | dev (100) | Best Retrieval | `Qwen2.5-3B-Instruct` | Baseline + chat tpl / 256 | — | — | — | — | — |
| **E7** | dev (100) | Best Retrieval | `Qwen2.5-3B-Instruct` | Pháp lý "Căn cứ..." / 256 | — | — | — | — | — |
| **E8** | dev (100) | Best Retrieval | `Qwen2.5-3B-Instruct` | Pháp lý "Căn cứ..." / 768 | — | — | — | — | — |
| **E9** | dev (100) | Best + Context fmt | `Qwen2.5-3B-Instruct` | Pháp lý + nhãn nguồn / 768 | — | — | — | — | — |
| **E0 (Test)** | **test (200)** | Baseline | `Qwen1.5-1.8B` | Baseline / 256 | — | — | — | — | — |
| **Final (Test)** | **test (200)** | Cấu hình tốt nhất | `Qwen2.5-3B-Instruct` | Cấu hình tốt nhất | — | — | — | — | — |
