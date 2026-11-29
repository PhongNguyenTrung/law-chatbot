# Bảng theo dõi tiến độ & Thực nghiệm (Project Tracker)

Tài liệu này cập nhật tiến độ từng giai đoạn và sổ nhật ký kết quả thực nghiệm (Ablation Log) của dự án `law-chatbot`.

> Kế hoạch chi tiết & kiến trúc xem tại: [`docs/PLAN.md`](PLAN.md)

---

## 1. Checklist Tiến độ theo Giai đoạn

### Giai đoạn 0 — Chuẩn bị môi trường & dữ liệu (21/11) ✅
- [x] Khung package chuẩn `src/lawrag` (`pyproject.toml`, editable install)
- [x] Quản lý đường dẫn tự động nhận diện Local vs Colab (`lawrag/config.py`)
- [x] Port nguyên văn 5 độ đo của Baseline + unit tests (`lawrag/eval/metrics.py`)
- [x] Tải `Dataset.zip` (16.439 văn bản trên macOS / 16.440 trên Linux) về local `data/raw/export_1`
- [x] Chia tập đánh giá cố định với `SEED = 42`: `dev = 100`, `test = 200` (`data/processed/res_{dev,test}.csv`)
- [x] Notebook khởi tạo Colab (`notebooks/00_colab_setup.ipynb`)
- [x] Khung báo cáo LaTeX tiếng Việt biên dịch bằng `tectonic` (`report/main.tex`)
- [x] Quy chuẩn dự án nghiên cứu ML (`docs/PLAN.md`, `docs/PROGRESS.md`, `AGENTS.md`, `configs/`, `seed.py`)

### Giai đoạn 1 — Khám phá dữ liệu (EDA - 1.0 điểm báo cáo) (21/11) ✅
- [x] Thống kê kho văn bản (16.439 tệp trên macOS): trung bình 4.188 từ (trung vị 2.578 từ, max 174.697 từ); 73,34% có tiêu đề "Điều X." (80.210 Điều), 81,03% có Khoản; 96,79% bị ngắt dòng cứng giữa cụm từ; 53,5% là Quyết định (QĐ).
- [x] Thống kê bộ câu hỏi RES (2.745 cặp QA): câu hỏi trung bình 30,6 từ; đáp án dài (trung bình 350,9 từ, trung vị 308 từ, 78,91% > 200 từ); 92,24% trích dẫn Điều, 64,55% mở đầu bằng "Căn cứ/Theo...".
- [x] Khôi phục nhãn văn bản cho 682/772 câu bị ghi "Không trích xuất được", nâng số câu có nhãn lên 2.655/2.745 (96,72%), ứng với 573 văn bản khác nhau.
- [x] Phân tích **độ phủ và lệch phân bố**: sau khi kiểm tra năm/địa phương ban hành (`match_citation`), chỉ còn **15 văn bản** (tương ứng **75 câu hỏi**, 2,73% RES) thực sự tồn tại trong `export_1`.
- [x] Tập benchmark truy hồi không rò rỉ `test`: `res_covered.csv` (**69 câu**, đã loại câu thuộc `test`) dùng để tinh chỉnh; `res_covered_test.csv` (**6 câu** thuộc `test`) đóng băng cùng `test`.
- [x] **Đóng băng tập đánh giá `eval_v2`** (`configs/eval_v2.json`, git tag `eval-v2`); `tests/test_eval_freeze.py` và `tests/test_system_boundary.py` kiểm soát ranh giới dữ liệu. Thống kê thiết kế tính trên 2.545 câu không thuộc `test` (đáp án trung bình 351,0 từ, 79,33% > 200 từ, 64,60% mở đầu "Căn cứ/Theo").
- [x] Xuất 3 biểu đồ PDF vào `report/figures/` và hoàn thành Mục 2 của báo cáo (`report/sections/02_du_lieu.tex`).

### Giai đoạn 2 — Tái lập Baseline & Khung đánh giá (21/11 – 28/11) ✅
- [x] Cài đặt module đánh giá truy hồi theo văn bản duy nhất (`lawrag/eval/retrieval_metrics.py`: Hit@1, Hit@5, Hit@10, MRR@10, Recall@k).
- [x] Cài đặt bộ chia đoạn Baseline (`lawrag/chunking/fixed_size.py`), khớp đúng 176.506 chunk như `Baseline.ipynb`.
- [x] Cài đặt FAISS Dense Index có lưu shard checkpoint `.npy` (`lawrag/index/dense_faiss.py`).
- [x] Tái lập chuẩn hành vi sinh câu trả lời của `Baseline.ipynb` (`configs/e0_baseline.yaml` giữ nguyên `return_new_tokens_only: false`, và `configs/e0b_baseline_clean.yaml` tách bỏ phần prompt lặp lại), cố định seed `42 + qid` cho từng câu.
- [x] Chạy hoàn tất [`notebooks/02_baseline_repro.ipynb`](../notebooks/02_baseline_repro.ipynb) trên Colab GPU L4 cho `dev`, `covered`, `test` và `covered_test`.

### Giai đoạn 3 — Cải thiện Truy hồi (23/11 – 29/11) ✅
- [x] **E1**: Bộ chia đoạn pháp lý `v3` (`src/lawrag/chunking/legal_structure.py`: tách theo Chương/Điều/Khoản `max_words=200, overlap_words=25` + tiêu đề ngữ cảnh `[Văn bản: <doc_id> (năm <year>) | <title> | <section>]`, 682.723 chunks trên 16.440 tệp Linux Colab) → nâng Hit@5 trên `covered` từ **0,1594 lên 0,4638**.
- [x] **E2a**: Đổi sang `bkai-foundation-models/vietnamese-bi-encoder` kèm tách từ song song `pyvi` và tích vô hướng chuẩn hoá → nâng Hit@5 lên **0,5942**, MRR@10 lên **0,4485**.
- [x] **E3a & E3**: Chỉ mục BM25 `v3` (`bm25s` + `pyvi` bảo toàn số hiệu có dấu `/`, nén mảng `int32` tối ưu RAM trên Colab, khóa `JAX_PLATFORMS=cpu`) và hợp nhất Weighted RRF (`configs/e3_hybrid.yaml`) → nâng Hit@5 lên **0,6522**, Hit@10 lên **0,7681**.
- [x] **E4 & E5**: Xếp hạng lại top-50 bằng Cross-Encoder `BAAI/bge-reranker-v2-m3` và cộng thưởng số hiệu/tên luật có đối chiếu năm ban hành (`configs/e4_rerank.yaml`, `configs/e5_doc_boost.yaml`) → nâng **Hit@1 = 0,5507** (gấp 9,5 lần E0), **Hit@5 = 0,8116** (gấp 5,1 lần E0), **Hit@10 = 0,8696**, **MRR@10 = 0,6804**. Toàn bộ mức tăng đến từ E4; E5 cho xếp hạng trùng E4 trên 69/69 câu `covered` và 100/100 câu `dev` (cơ chế cộng thưởng chỉ kích hoạt ở 5 câu `covered`, đều đã đúng hạng 1 ở E4).

### Giai đoạn 4 — Cải thiện Sinh câu trả lời & Tích hợp ngữ cảnh (25/11 – 29/11) ✅
- [x] **E5b**: Cầu nối đánh giá riêng tác động tầng truy hồi E5 khi ghép với `Qwen/Qwen1.5-1.8B` (trên `covered`, ROUGE-L tăng từ 0,1304 ở E0b lên 0,1798).
- [x] **E6**: Đổi sang `Qwen/Qwen2.5-3B-Instruct` (3,09B < 4B tham số, `bfloat16`, giải mã tham lam tất định) → trên `covered`, Cosine tăng lên **0,7873**, ROUGE-L lên **0,3098**. Bước này gộp mô hình, chat template, giải mã tham lam, `repetition_penalty` và dtype.
- [x] **E7**: Thiết kế Prompt pháp lý 3 nhánh (*"Căn cứ theo..."*, không bịa số hiệu ngoài ngữ cảnh) → trên `dev`, BLEU tăng gấp hơn hai lần từ 0,0941 lên **0,2024**; trên `covered`, Cosine đạt **0,8387**.
- [x] **E8 (Hệ thống đứng đầu trên `dev`)**: Mở rộng `max_new_tokens` từ `256` lên `768` bám phân bố độ dài đáp án không thuộc `test` → lập đỉnh trên cả 5 độ đo thực sinh ở cả `dev` (**Cosine = 0,7348 · Jaccard = 0,2857 · Overlap = 0,3778 · BLEU = 0,2776 · ROUGE-L = 0,2138**) và `covered` (**Cosine = 0,8465 · BLEU = 0,4050 · ROUGE-L = 0,4079**).
- [x] **E9**: Thử nghiệm gộp tiêu đề nguồn + khử trùng + đảo thứ tự *Lost-in-the-Middle* (`[1, 3, 5, 4, 2]`), điểm trung bình thấp hơn E8 nhưng chênh lệch không có ý nghĩa thống kê (trừ Cosine, Jaccard trên `dev`); trên `covered` phần lớn khoảng cách do qid 288 lặp suy biến. Chốt **E8** làm hệ thống cuối.
- [x] Chạy đánh giá 1 lần duy nhất (`--allow-test`) trên tập đóng băng **`test` (200 câu)** và **`covered_test` (6 câu)** qua `scripts/run_batch_eval.py`.

### Giai đoạn 5 — Demo (2.0 điểm) (26/11 – 29/11) ✅
- [x] Ứng dụng giao diện Web **Gradio** thiết kế theo phong cách cổng tra cứu văn bản pháp quy (`app/gradio_app.py`: loại bỏ emoji trang trí, dùng bộ phông chữ Be Vietnam Pro + Newsreader + IBM Plex Mono, hỗ trợ Sáng/Tối, thẻ điều khoản nguyên văn HTML-safe kèm gạch chân từ khoá trùng khớp, hỗ trợ cả `--retrieval-only` trên CPU).
- [x] Sổ tay chạy một chạm trên Colab (`notebooks/05_demo_colab.ipynb`) đã kiểm thử thực tế trên Colab Python 3.13 GPU L4.

### Giai đoạn 6 — Hoàn thiện Báo cáo LaTeX (5.0 điểm) (25/11 – 29/11) ✅
- [x] Tự động sinh toàn bộ 4 bảng `booktabs` (`report/tables/*.tex`) và biểu đồ `report/figures/ablation_progression.pdf` từ `results/*_summary.json` (`scripts/make_tables.py`).
- [x] Hoàn thiện toàn bộ các mục từ Tóm tắt đến Hướng dẫn chạy (`report/sections/00_tom_tat.tex` → `07_huong_dan_chay.tex`), phân tích định tính & 4 nhóm lỗi truy vết theo `qid` thực tế.
- [x] Biên dịch sạch `report/build/main.pdf` bằng `tectonic` và vượt qua toàn bộ unit tests (`pytest`).
- [x] Rà soát kết quả (29/11): `scripts/analyze_results.py` → `results/analysis_summary.json`, `report/tables/significance.tex`, `report/tables/citation_support.tex`; thêm Mục 8 *Kết luận và hạn chế*, bảng ví dụ demo ở Mục 7; sửa các khẳng định quá mức ở Mục 5–6; **94/94 unit tests**.

---

## 2. Sổ nhật ký Thực nghiệm — Truy hồi (`covered` = 69 câu có văn bản trong kho, không thuộc `test`; `covered_test` = 6 câu thuộc `test`)

| Mã TN | Cấu hình (`configs/`) | Tập | Hit@1 | Hit@5 | Hit@10 | MRR@10 | TG (s) | Ghi chú |
|---|---|---|---:|---:|---:|---:|---:|---|
| **E0** | `e0_baseline.yaml` | covered (69) | 0,0580 | 0,1594 | 0,2319 | 0,1029 | 38,82 | Baseline gốc (2.000 ký tự, lower, L2) |
| **E1** | `e1_legal_chunk.yaml` | covered (69) | 0,1884 | 0,4638 | 0,6087 | 0,3037 | 47,25 | Chia theo Điều/Khoản (`w=200`) + tiêu đề |
| **E2a** | `e2a_bkai.yaml` | covered (69) | 0,3333 | 0,5942 | 0,6812 | 0,4485 | 50,35 | `vietnamese-bi-encoder` (`pyvi` + IP) |
| **E3a** | `e3a_bm25_only.yaml` | covered (69) | 0,3478 | 0,5072 | 0,6087 | 0,4262 | 2,73 | Nhánh từ khoá BM25 độc lập (`bm25s` + `pyvi`) |
| **E3** | `e3_hybrid.yaml` | covered (69) | 0,3478 | 0,6522 | 0,7681 | 0,4980 | 46,07 | Hợp nhất BM25 + Dense qua RRF |
| **E4** | `e4_rerank.yaml` | covered (69) | **0,5507** | **0,8116** | **0,8696** | **0,6804** | 65,03 | + Cross-Encoder `bge-reranker-v2-m3` |
| **E5** | `e5_doc_boost.yaml` | covered (69) | **0,5507** | **0,8116** | **0,8696** | **0,6804** | 50,26 | + Ưu tiên số hiệu & tên luật; xếp hạng trùng E4 ở 69/69 câu |
| **E0 (Test)** | `e0_baseline.yaml` | **covered_test (6)** | 0,1667 | 0,3333 | 0,3333 | 0,2083 | 13,04 | Kiểm thử truy hồi đóng băng |
| **E8/E5 (Test)** | `e8_max_tokens.yaml` | **covered_test (6)** | **0,6667** | **1,0000** | **1,0000** | **0,8056** | 12,67 | Đạt 6/6 câu trong top-5 |

---

## 3. Sổ nhật ký Thực nghiệm — Sinh câu trả lời (End-to-End QA trên `dev` = 100, `covered` = 69, `test` = 200, `covered_test` = 6)

> **Lưu ý:** Cột `Cosine` luôn tính bằng mô hình cố định `keepitreal/vietnamese-sbert` cho mọi thí nghiệm. Ở `E0`, điểm `Overlap` cao là hệ quả giả tạo của việc lặp lại toàn bộ *prompt* dài ~2.335–2.387 từ.

| Mã TN | Tập | Cosine | Jaccard | Overlap | BLEU | ROUGE-L | Từ TB | `ctx_Hit@5` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **E0** | dev (100) | 0,6786 | 0,1802 | 0,7427 | 0,1083 | 0,0806 | 2.386,7 | 0,0000 |
| **E0b** | dev (100) | 0,5702 | 0,1511 | 0,1755 | 0,1210 | 0,1413 | 160,3 | 0,0000 |
| **E5b** | dev (100) | 0,5702 | 0,1555 | 0,1681 | 0,1142 | 0,1370 | 154,2 | 0,0102 |
| **E6** | dev (100) | 0,6820 | 0,2322 | 0,1768 | 0,0941 | 0,1666 | 93,5 | 0,0102 |
| **E7** | dev (100) | 0,7227 | 0,2729 | 0,2773 | 0,2024 | 0,2005 | 176,0 | 0,0102 |
| **E8 (Chốt)** | dev (100) | **0,7348** | **0,2857** | **0,3778** | **0,2776** | **0,2138** | 301,0 | 0,0102 |
| **E9** | dev (100) | 0,7169 | 0,2748 | 0,3735 | 0,2714 | 0,2118 | 292,0 | 0,0102 |
| **E0** | covered (69) | 0,7336 | 0,2306 | 0,8091 | 0,1270 | 0,1229 | 2.324,5 | 0,1594 |
| **E0b** | covered (69) | 0,5369 | 0,1481 | 0,1673 | 0,1119 | 0,1304 | 149,7 | 0,1594 |
| **E5b** | covered (69) | 0,6084 | 0,1808 | 0,1939 | 0,1258 | 0,1798 | 157,1 | 0,7971 |
| **E6** | covered (69) | 0,7873 | 0,3696 | 0,2920 | 0,1906 | 0,3098 | 113,7 | 0,7971 |
| **E7** | covered (69) | 0,8387 | 0,4291 | 0,3856 | 0,2589 | 0,3816 | 156,3 | 0,7971 |
| **E8 (Chốt)** | covered (69) | **0,8465** | **0,4580** | **0,5585** | **0,4050** | **0,4079** | 306,2 | 0,7971 |
| **E9** | covered (69) | 0,8350 | 0,4411 | 0,5257 | 0,3862 | 0,3821 | 289,1 | 0,7971 |
| **E0 (Test)** | **test (200)** | 0,6753 | 0,1834 | 0,7483 | 0,1087 | 0,0832 | 2.334,8 | 0,0101 |
| **E0b (Test)** | **test (200)** | 0,5793 | 0,1542 | 0,1737 | 0,1207 | 0,1413 | 154,3 | 0,0101 |
| **E8 (Test)** | **test (200)** | **0,7225** | **0,2780** | **0,4098** | **0,2874** | **0,2113** | 335,4 | **0,0303** |
| **E0 (CovTest)** | **covered_test (6)** | 0,7521 | 0,2683 | 0,8563 | 0,1575 | 0,1736 | 2.298,5 | 0,3333 |
| **E0b (CovTest)** | **covered_test (6)** | 0,5340 | 0,1403 | 0,1706 | 0,0744 | 0,1294 | 138,5 | 0,3333 |
| **E8 (CovTest)** | **covered_test (6)** | **0,9061** | **0,4668** | **0,5325** | **0,4257** | **0,3890** | 273,7 | **1,0000** |

---

## 4. Phân tích bổ sung (`scripts/analyze_results.py`, 29/11)

Khoảng tin cậy 95% là bootstrap ghép cặp 10.000 lần trên kết quả từng câu (`results/analysis_summary.json`).

| So sánh | Tập | Kết luận |
|---|---|---|
| E1 − E0, E4 − E3 | covered | Hit@1, Hit@5, MRR@10 đều có ý nghĩa thống kê |
| E2a − E1 | covered | Hit@1, MRR@10 có ý nghĩa; Hit@5 không |
| E3a − E2a, E3 − E2a | covered | Không có ý nghĩa (E3a/E2a: 19 thắng, 19 thua theo MRR@10) |
| E5 − E4 | covered, dev | Xếp hạng trùng nhau |
| E5b − E0b | dev / covered | Không khác biệt / Cosine, ROUGE-L có ý nghĩa |
| E8 − E7 | dev | Cosine, BLEU, ROUGE-L có ý nghĩa |
| E8 − E9 | dev / covered | Chỉ Cosine, Jaccard trên dev có ý nghĩa; ROUGE-L 47 thắng / 52 thua trên dev |
| E8 − E0, E8 − E0b | test | Cả 5 độ đo có ý nghĩa (Token Overlap: E0 cao hơn) |

Câu trả lời nêu số hiệu văn bản không có trong câu hỏi lẫn ngữ cảnh (ngữ cảnh dựng lại từ kho, cận dưới): E8 3/100 (`dev`), 0/69 (`covered`), 8/200 (`test`). Câu trả lời chứa chữ Hán: E0b 23/100 `dev`, 16/69 `covered`; E6–E8 0; E9 1 câu mỗi tập.
