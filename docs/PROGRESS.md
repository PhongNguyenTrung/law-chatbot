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
- [x] Thống kê kho văn bản (16.439 file): trung bình 4.188 từ (trung vị 2.578 từ, max 174.697 từ); 73,34% có tiêu đề "Điều X." (80.210 Điều), 81,03% có Khoản; 96,79% bị ngắt dòng cứng giữa cụm từ (quét toàn văn); 53,5% là Quyết định (QĐ).
- [x] Thống kê bộ câu hỏi RES (2.745 cặp QA): câu hỏi trung bình 30,6 từ; đáp án dài (trung bình 350,9 từ, trung vị 308 từ, 78,91% > 200 từ); 92,24% trích dẫn Điều, 64,55% mở đầu bằng "Căn cứ/Theo...".
- [x] Khôi phục nhãn văn bản cho 682/772 câu bị ghi "Không trích xuất được" (ánh xạ tên Luật Quốc hội sang số hiệu, sửa số hiệu bị cắt cụt trong cột Excel, bỏ số hiệu trùng, gộp các cách viết khác nhau của cùng một luật), nâng số câu có nhãn lên 2.655/2.745 (96,72%), ứng với 573 văn bản khác nhau.
- [x] Phân tích **độ phủ và lệch phân bố**: khớp số hiệu thô (tên file + trường "Số:") được 19 văn bản / 79 câu, nhưng 4 số hiệu là văn bản khác năm (`145/QĐ-TTg`, `177/TTg`, `282/QĐ-TTg`, `07/VBHN-VPQH`). Sau khi kiểm tra năm/địa phương ban hành (`match_citation`), chỉ còn **15 văn bản** (tương ứng **75 câu hỏi**, 2,73% RES) thực sự tồn tại trong `export_1`; phần lớn RES hỏi về Thông tư NHNN & Luật TCTD 2024–2025 chưa có trong `export_1`.
- [x] Tập benchmark Retrieval không rò rỉ `test`: `res_covered.csv` (**69 câu**, đã loại câu thuộc `test`) dùng để tinh chỉnh; `res_covered_test.csv` (**6 câu** thuộc `test`) đóng băng cùng `test`. Chỉ `scripts/make_splits.py` ghi các file split; `scripts/eda.py` chỉ đọc `dev`/`covered`.
- [x] **Đóng băng tập đánh giá `eval_v2`** (`configs/eval_v2.json`, git tag `eval-v2`; thay `eval_v1` trước E0 vì còn sót nhãn cắt cụt `72/2025/QH`, `47/2010/QH`; 4 tập không đổi, chỉ nhãn đổi): mã băm nhãn RES + danh sách qid của `dev`/`test`/`covered`/`covered_test`; `tests/test_eval_freeze.py` báo lỗi nếu thay đổi. `tests/test_system_boundary.py` chặn code hệ thống đọc RES. Thống kê thiết kế tính trên 2.545 câu không thuộc `test` (đáp án trung bình 351,0 từ, 79,33% > 200 từ, 64,60% mở đầu "Căn cứ/Theo").
- [x] Xuất 3 biểu đồ PDF vào `report/figures/` và hoàn thành mục 2 của báo cáo (`report/sections/02_du_lieu.tex`).

### Giai đoạn 2 — Tái lập Baseline & Khung đánh giá (21/11) ✅ (Code & Report sẵn sàng; chờ chạy GPU trên Colab)
- [x] Cài đặt module đánh giá truy hồi (`lawrag/eval/retrieval_metrics.py`: Hit@1, Hit@5, Hit@10, MRR@10, Recall@k theo số hiệu văn bản chuẩn hoá).
- [x] Cài đặt bộ chia đoạn Baseline (`lawrag/chunking/fixed_size.py`): chép lại thuật toán `RecursiveCharacterTextSplitter` của LangChain (giữ dấu phân tách ở đầu mảnh, không chuẩn hoá NFC). Đối chiếu trên toàn bộ 16.440 tệp trong `Dataset.zip`: trùng khớp LangChain ở mọi tệp, ra đúng 176.506 chunk như `Baseline.ipynb` (`scripts/baseline_stats.py`). Thư mục `export_1` giải nén trên macOS chỉ có 16.439 tệp vì `khôngsố.txt` và `Khôngsố.txt` trùng tên khi không phân biệt hoa thường; Colab (Linux) có đủ 16.440 tệp.
- [x] Cài đặt FAISS Dense Index tối ưu (`lawrag/index/dense_faiss.py`: chỉ embed 1 lần thay vì lặp 2 lần như `Baseline.ipynb`, hỗ trợ lưu shard checkpoint `.npy` lên Drive để tự động resume).
- [x] Cài đặt LLM wrapper & Prompt (`lawrag/generation/llm.py`, `prompts.py`) và phát hiện lỗi rò rỉ prompt của Baseline (`return_full_text=True`); tách thành 2 cấu hình `configs/e0_baseline.yaml` và `configs/e0b_baseline_clean.yaml`.
- [x] Cài đặt runner lưu log chuẩn hóa kèm checkpoint từng câu hỏi & git commit (`lawrag/eval/runner.py`, `scripts/build_index.py`, `scripts/run_eval.py`).
- [x] Sửa theo review PR #2: bỏ cắt prompt ở 3.072 token; Hit@k/MRR@k chế độ truy hồi tính trên k văn bản khác nhau (lấy thêm chunk khi cần); chế độ E2E đổi tên thành `ctx_Hit@k`/`ctx_MRR@k` (văn bản của 5 chunk đưa vào LLM) và chỉ lấy trung bình trên câu có nhãn; luôn kiểm tra `match_citation` khi chấm; checkpoint ghi nguyên tử kèm mã băm cấu hình; tên thư mục index có `CHUNKER_VERSION`.
- [x] Sửa theo review PR #2 (lần 3): xác định cấu hình sinh thật của Baseline bằng cách chạy lại đúng `transformers` 4.57.1 và `langchain-huggingface` 1.0.1 (`scripts/check_baseline_generation.py`). `max_new_tokens=256` truyền vào `llm.generate` và `temperature=0`, `max_length=1024` trong `model_kwargs` đều bị bỏ qua; pipeline dùng mặc định của nó: tối đa 256 token mới, lấy mẫu `temperature=0.7`, `top_k=50`, fp32. E0/E0b đặt đúng các giá trị này và seed `42 + qid` cho từng câu; với cùng trạng thái RNG, `HuggingFaceGenerator` cho đầu ra trùng pipeline transformers (5/5 seed). Thêm dấu vân tay chunk cho shard/index, đưa nguồn gốc index vào mã băm checkpoint, tách `prompt_style` khỏi `use_chat_template`.
- [x] Tạo notebook Colab [`notebooks/02_baseline_repro.ipynb`](../notebooks/02_baseline_repro.ipynb) và viết hoàn chỉnh Mục 3 của báo cáo LaTeX (`report/sections/03_baseline.tex`).
- [ ] Chạy [`notebooks/02_baseline_repro.ipynb`](../notebooks/02_baseline_repro.ipynb) trên Colab GPU L4 để điền số thực nghiệm E0 & E0b vào bảng dưới.

### Giai đoạn 3 — Cải thiện Retrieval (23/11 – 25/11) ✅ (Code & Notebook đã qua 2 vòng review sâu; đã có kết quả BM25 + `pyvi` local trên `covered=69` & `dev=100`, chờ chạy GPU Colab cho Dense/Hybrid/Rerank)
- [x] **E1**: Bộ chia đoạn pháp lý `v3` (`src/lawrag/chunking/legal_structure.py`: chuẩn hoá gạch ngang Unicode `U+2011`, nối dòng ngắt cứng sau chữ thường/chữ số và khôi phục tiêu đề bị ngắt đôi dòng, tách theo Chương/Điều/Khoản `max_words=200, overlap_words=25` vừa khít cửa sổ 256 subword của PhoBERT, chỉ lặp câu dẫn trên Điều thực sự, gắn prefix `[Văn bản: <doc_id> (năm <year>) | <title> | <section>]`) → tạo **682.687 chunks** trên 16.439 tệp (`configs/e1_legal_chunk.yaml`, giữ nguyên `metric: l2, normalize_embeddings: false` của E0 để cô lập đúng 1 nhân tố chunking).
- [x] **E2**: Cấu hình so sánh mô hình Embedding tiếng Việt (`configs/e2a_bkai.yaml` — `vietnamese-bi-encoder` bật `word_segment_dense: true` song song bằng `pyvi` cho kiến trúc PhoBERT-v2; `configs/e2b_bgem3.yaml` — `bge-m3` giữ nguyên văn bản gốc cho SentencePiece).
- [x] **E3**: Chỉ mục thưa BM25 tiếng Việt `v3` (`src/lawrag/index/bm25.py`, backend `bm25s` + tách từ song song `pyvi` bảo toàn mọi mã số hiệu/ngày tháng có dấu `/` kể cả gạch ngang Unicode) & Bộ truy hồi lai Weighted RRF (`src/lawrag/retrieval/hybrid.py`, lấy Top-100 mỗi nhánh trước RRF Top-50 theo ADR-0002, bất biến thứ hạng prefix khi over-fetch đếm 10 văn bản duy nhất, `configs/e3a_bm25_only.yaml`, `configs/e3_hybrid.yaml`). Đã benchmark **E3a (BM25 + `pyvi`)** trên toàn bộ 682.687 chunks ở local: **Hit@1 = 0,3478 · Hit@5 = 0,5072 · Hit@10 = 0,6087 · MRR@10 = 0,4262** trên `covered` (1,42s / 69 câu; trên `dev` 100 câu: Hit@10 = 0,0102 do chỉ có văn bản thuộc 2,73% độ phủ kho).
- [x] **E4**: Cross-Encoder Reranker (`src/lawrag/retrieval/rerank.py`, `BAAI/bge-reranker-v2-m3`, tương thích cả `sentence-transformers` v3/v4+, cache 1 truy vấn để chỉ rerank đúng 1 lần trên `candidate_k=50`, `configs/e4_rerank.yaml`).
- [x] **E5**: Bộ trích xuất số hiệu & tên Luật tự động hoàn toàn từ kho văn bản `export_1/` (`src/lawrag/retrieval/doc_filter.py`: tự trích 54 alias Luật Quốc hội sạch nhiễu dòng số hiệu, chuẩn hoá gạch ngang Unicode, kiểm tra biên từ và đối chiếu năm ban hành cho số hiệu khuyết năm, vượt qua `tests/test_system_boundary.py`) + Metadata Boosting ưu tiên đoạn trùng từ khoá câu hỏi (`configs/e5_doc_boost.yaml`).
- [x] Factory thống nhất (`src/lawrag/retrieval/factory.py`), cập nhật `scripts/build_index.py` & `scripts/run_eval.py`, **72/72 unit tests pass**, và tạo notebook Colab [`notebooks/03_retrieval_ablation.ipynb`](../notebooks/03_retrieval_ablation.ipynb).
- [ ] Chạy [`notebooks/03_retrieval_ablation.ipynb`](../notebooks/03_retrieval_ablation.ipynb) trên Colab GPU L4 để điền đầy đủ kết quả E1 → E5 vào bảng dưới.

### Giai đoạn 4 — Cải thiện Generation & Tích hợp ngữ cảnh (25/11) ✅ (Code, Configs E6–E9 & Notebook sẵn sàng; chờ chạy GPU Colab)
- [x] **E6**: Thay LLM base (`Qwen/Qwen1.5-1.8B`) bằng Instruct LLM `< 4B` (`Qwen/Qwen2.5-3B-Instruct` — 3,09B tham số, có chốt kiểm tra `< 4.000.000.000` tham số lúc nạp mô hình), dùng chat template, giải mã tất định (`do_sample: false`), tự thích ứng `bf16_or_fp16` (L4/T4/CPU) và tách bỏ phần prompt khỏi câu trả lời (`configs/e6_instruct_llm.yaml`).
- [x] **E7**: Thiết kế Prompt theo văn phong pháp lý chuẩn (*"Căn cứ theo ... quy định về ... như sau:"*, dựa trên thống kê 2.545 câu không thuộc `test`), xử lý trung thực trường hợp văn bản mới chưa có trong kho để không bịa số hiệu giả (`configs/e7_legal_prompt.yaml`).
- [x] **E8**: Mở rộng `max_new_tokens` từ `256` lên `768` bám phân bố độ dài đáp án không thuộc `test` (trung bình 351,0 từ, phân vị 90 là 579,6 từ) để gỡ phạt độ dài của BLEU & ROUGE-L recall (`configs/e8_max_tokens.yaml`).
- [x] **E9**: Module tích hợp ngữ cảnh (`src/lawrag/generation/context.py`, `configs/e9_context_integration.yaml`): loại bỏ tiêu đề `[Văn bản: ...]` lặp kép, khử đoạn trùng cùng tệp (`Jaccard >= 0,85`) và sắp xếp *Lost-in-the-Middle* (`[rank1, rank3, ..., rank4, rank2]`).
- [x] Pipeline thống nhất (`src/lawrag/pipeline.py` dùng chung cho CLI, Notebook và Gradio Demo Phase 5), kiểm thử tự động chuỗi đổi đúng 1 biến giữa `E6 -> E7 -> E8 -> E9` (`tests/test_phase4_generation.py`, **79/79 unit tests pass**) và tạo notebook Colab [`notebooks/04_generation_ablation.ipynb`](../notebooks/04_generation_ablation.ipynb).
- [ ] Chạy [`notebooks/04_generation_ablation.ipynb`](../notebooks/04_generation_ablation.ipynb) trên Colab GPU L4 cho `dev` (100 câu) & `covered` (69 câu), sau đó mở khoá `--allow-test` chạy chốt 1 lần duy nhất trên **Test (200 câu)** và **Covered Test (6 câu)**.

### Giai đoạn 5 — Demo (2.0 điểm) (26/11) ✅ (Code Gradio & Notebook 1-click sẵn sàng; chờ chạy thử trên Colab GPU)
- [x] Ứng dụng giao diện **Gradio** (`app/gradio_app.py` kế thừa `RAGPipeline`, tương thích Gradio 4.x/5.x, hiển thị câu trả lời, thời gian phản hồi, thẻ đóng/mở căn cứ pháp lý HTML-safe kèm tô sáng từ khoá và 9 câu hỏi mẫu bao quát cả trong kho lẫn kiểm tra chống ảo giác ngoài kho; hỗ trợ cả `--retrieval-only` trên CPU).
- [x] Notebook Demo chạy 1-click trên Colab (`notebooks/05_demo_colab.ipynb`: tự động nạp chỉ mục dựng sẵn trên Google Drive, in trình diễn 5 câu hỏi mẫu ngay trong output notebook và mở giao diện Web Gradio `share=True`) kèm unit tests (`tests/test_phase5_demo.py`).

### Giai đoạn 6 — Hoàn thiện Báo cáo LaTeX (5.0 điểm) (25/11 – 29/11) ⏳
- [x] Script tự động xuất bảng LaTeX `booktabs` & biểu đồ từ `results/*_summary.json` (`scripts/make_tables.py` + `tests/test_make_tables.py`).
- [x] Viết hoàn chỉnh Mục 4 Phương pháp cải tiến E1→E9 (`report/sections/04_phuong_phap.tex`) và Mục 5.1 Thiết lập thực nghiệm + khung bảng tự động (`report/sections/05_thuc_nghiem.tex`), biên dịch sạch bằng `tectonic` không tràn lề.
- [ ] Điền bình luận phân tích số liệu Mục 5, Phân tích lỗi Mục 6 và Hướng dẫn chạy Mục 7 sau khi đồng bộ kết quả GPU Colab.
- [ ] Kiểm tra chéo toàn bộ số liệu và đóng gói nộp bài trước **29/11 23:59**.

---

## 2. Sổ nhật ký Thực nghiệm — Truy hồi (Retrieval Ablation trên `covered` = 69 câu có văn bản trong kho, không thuộc `test` & `dev` = 100 câu; `covered_test` = 6 câu chỉ chạy cùng `test` ở cuối)

| Mã TN | Cấu hình (`configs/`) | Chunking | Retriever / Embedding | Reranker | Hit@1 | Hit@5 | Hit@10 | MRR@10 | Ghi chú |
|---|---|---|---|---|---:|---:|---:|---:|---|
| **E0** | `e0_baseline.yaml` | 2000 ký tự, lower | `vietnamese-sbert` (L2, top-5) | — | — | — | — | — | Baseline gốc |
| **E1** | `e1_legal_chunk.yaml` | Theo Điều/Khoản (`w=200`) + prefix | `vietnamese-sbert` (L2) | — | — | — | — | — | Cô lập 1 nhân tố chunking |
| **E2a** | `e2a_bkai.yaml` | Theo Điều/Khoản (`w=200`) + prefix | `vietnamese-bi-encoder` (`pyvi` + IP) | — | — | — | — | — | Đổi embedding tiếng Việt |
| **E2b** | `e2b_bgem3.yaml` | Theo Điều/Khoản (`w=200`) + prefix | `bge-m3` (IP) | — | — | — | — | — | Đổi embedding đa ngữ |
| **E3a** | `e3a_bm25_only.yaml` | Theo Điều/Khoản (`w=200`) + prefix | BM25 (`bm25s` + `pyvi`, local) | — | 0.3478 | 0.5072 | 0.6087 | 0.4262 | Nhánh từ khoá độc lập (1,42s) |
| **E3** | `e3_hybrid.yaml` | Theo Điều/Khoản (`w=200`) + prefix | BM25 + Dense (RRF) | — | — | — | — | — | Truy hồi lai |
| **E4** | `e4_rerank.yaml` | Theo Điều/Khoản (`w=200`) + prefix | BM25 + Dense (RRF) | Cross-Encoder | — | — | — | — | Rerank top-50 → top-5 |
| **E5** | `e5_doc_boost.yaml` | Theo Điều/Khoản (`w=200`) + prefix | Hybrid + Boost số hiệu VB (đối chiếu năm) | Cross-Encoder | — | — | — | — | Ưu tiên số hiệu khớp câu hỏi |

---

## 3. Sổ nhật ký Thực nghiệm — Sinh câu trả lời (End-to-End QA trên `dev` 100 câu & `test` 200 câu)

> **Lưu ý:** Cột `Cosine` luôn tính bằng mô hình cố định `keepitreal/vietnamese-sbert` để đảm bảo công bằng tuyệt đối với Baseline.

| Mã TN | Tập | Retrieval | LLM (< 4B) | Prompt / Max tokens | Cosine | Jaccard | Overlap | BLEU | ROUGE-L |
|---|---|---|---|---|---:|---:|---:|---:|---:|
| **E0** | dev (100) | Baseline | `Qwen1.5-1.8B` | Baseline (`full_text`) / 256 | — | — | — | — | — |
| **E0b** | dev (100) | Baseline | `Qwen1.5-1.8B` | Baseline (`new_tokens`) / 256 | — | — | — | — | — |
| **E5b** | dev (100) | Best Retrieval (E5) | `Qwen1.5-1.8B` | Baseline (`new_tokens`) / 256 | — | — | — | — | — |
| **E6** | dev (100) | Best Retrieval (E5) | `Qwen2.5-3B-Instruct` | Baseline + chat tpl / 256 | — | — | — | — | — |
| **E7** | dev (100) | Best Retrieval | `Qwen2.5-3B-Instruct` | Pháp lý "Căn cứ..." / 256 | — | — | — | — | — |
| **E8** | dev (100) | Best Retrieval | `Qwen2.5-3B-Instruct` | Pháp lý "Căn cứ..." / 768 | — | — | — | — | — |
| **E9** | dev (100) | Best + Context fmt | `Qwen2.5-3B-Instruct` | Pháp lý + nhãn nguồn / 768 | — | — | — | — | — |
| **E0 (Test)** | **test (200)** | Baseline | `Qwen1.5-1.8B` | Baseline / 256 | — | — | — | — | — |
| **Final (Test)** | **test (200)** | Cấu hình tốt nhất | `Qwen2.5-3B-Instruct` | Cấu hình tốt nhất | — | — | — | — | — |
