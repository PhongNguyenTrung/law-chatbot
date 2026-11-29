# law-chatbot

Hệ thống hỏi đáp pháp luật tiếng Việt dựa trên **Retrieval-Augmented Generation (RAG)**, cải tiến từ hệ thống baseline của bài tập [RAG-assignment](RAG-assignment/RAG_Assignment.pdf).

> 📋 **Theo dõi dự án & Tài liệu học tập ngay trong repo ([`docs/`](docs/README.md)):**
> - [**`docs/PLAN.md`**](docs/PLAN.md) — Kế hoạch tổng thể, kiến trúc hệ thống, thiết kế thực nghiệm (E0–E9) và lịch trình.
> - [**`docs/PROGRESS.md`**](docs/PROGRESS.md) — Checklist tiến độ từng giai đoạn và bảng ghi kết quả thực nghiệm (Ablation Log).
> - [**`docs/adr/`**](docs/adr/README.md) — Hồ sơ Quyết định Kiến trúc theo chuẩn Michael Nygard (`ADR-0001` → `ADR-0004`).
> - [**`docs/knowledge/rag-foundations.md`**](docs/knowledge/rag-foundations.md) — Cẩm nang lý thuyết nền tảng (Sparse BM25, Dense FAISS, RRF, Bi-Encoder vs. Cross-Encoder Reranker).
> - [**`AGENTS.md`**](AGENTS.md) — Quy chuẩn tái lập nghiên cứu và quy tắc cập nhật tiến độ.

## Cấu trúc thư mục

```
RAG-assignment/      Đề bài (PDF), notebook Baseline.ipynb, RES.xlsx (2.745 cặp QA)
docs/                PLAN.md (kế hoạch) & PROGRESS.md (bảng theo dõi tiến độ & kết quả)
configs/             File cấu hình YAML cho từng thí nghiệm (e0_baseline.yaml, ...)
src/lawrag/          Package mã nguồn chính
  config.py          Đường dẫn tự động nhận diện Colab / Local (ghi đè qua biến LAWRAG_*)
  seed.py            Cố định random seed (Python, NumPy, PyTorch)
  data/              Đọc RES.xlsx, chia tập dev/test cố định, đọc kho văn bản
  chunking/          Chia văn bản (fixed-size baseline vs. theo cấu trúc Điều/Khoản)
  index/             FAISS dense index & BM25 sparse index
  retrieval/         Dense, Hybrid (BM25 + Dense RRF), Cross-Encoder Reranker
  generation/        Khởi tạo LLM (< 4B) và quản lý prompt
  eval/metrics.py    5 độ đo sao y baseline (Cosine, Jaccard, Token Overlap, BLEU, ROUGE-L)
scripts/             CLI chạy độc lập: make_splits.py, eda.py, build_index.py, run_eval.py
notebooks/           00_colab_setup.ipynb + các notebook chạy trên Colab GPU
tests/               Unit tests (pytest)
report/              Báo cáo LaTeX tiếng Việt (biên dịch bằng XeLaTeX / tectonic)
data/ artifacts/ results/   (gitignored) Dữ liệu thô, index và file CSV kết quả
```

## Kết quả thực nghiệm nổi bật

- **Truy hồi văn bản (`covered` = 69 câu tinh chỉnh · `covered_test` = 6 câu kiểm thử đóng băng)**:
  - Trên `covered`: **Hit@1** tăng từ `5,80%` lên **`55,07%`** (gấp 9,5 lần Baseline), **Hit@5** từ `15,94%` lên **`81,16%`**, **Hit@10** từ `23,19%` lên **`86,96%`**, **MRR@10** từ `0,1029` lên **`0,6804`**.
  - Trên `covered_test`: **Hit@5** đạt **`100,00%`** (`6/6` câu, so với `33,33%` của Baseline), **MRR@10** đạt **`0,8056`**.
- **Sinh câu trả lời đầu-cuối (`test` = 200 câu đóng băng, cấu hình chốt `configs/e8_max_tokens.yaml`)**:
  - **Cosine Similarity**: **`0,7225`** (so với `0,6753` của Baseline gốc `E0` và `0,5793` của bản tách *prompt* `E0b`; trên `covered_test` đạt **`0,9061`**).
  - **Jaccard Similarity**: **`0,2780`** (so với `0,1834` của `E0` và `0,1542` của `E0b`).
  - **BLEU**: **`0,2874`** (gấp **2,64 lần** `E0 = 0,1087`; trên `covered_test` đạt **`0,4257`**).
  - **ROUGE-L**: **`0,2113`** (gấp **2,54 lần** `E0 = 0,0832`; trên `covered_test` đạt **`0,3890`**).

## Chạy bản trình diễn Web Gradio & Google Colab

- **Chạy 1 chạm trên Google Colab (GPU T4 / L4)**: mở trực tiếp [`notebooks/05_demo_colab.ipynb`](notebooks/05_demo_colab.ipynb), hệ thống tự động nạp chỉ mục dựng sẵn trên Google Drive, in 5 câu hỏi mẫu và mở giao diện Web Gradio (`share=True`).
- **Chạy trực tiếp qua dòng lệnh**:
  ```bash
  python app/gradio_app.py --config configs/e8_max_tokens.yaml --share
  python app/gradio_app.py --config configs/e3a_bm25_only.yaml --retrieval-only   # chạy nhanh trên CPU
  ```

## Chạy trên Google Colab (Tái lập toàn bộ thực nghiệm)

1. Vào Colab ▸ 🔑 **Secrets**: thêm `HF_TOKEN` và `GH_TOKEN` (GitHub fine-grained token có quyền đọc repo `law-chatbot`), bật *Notebook access*.
2. Mở [`notebooks/00_colab_setup.ipynb`](notebooks/00_colab_setup.ipynb) trên Colab (*File ▸ Open notebook ▸ GitHub*), chọn GPU **L4**, chạy toàn bộ các ô.
   - Notebook sẽ clone/pull repo, cài `pip install -e .[rag]`, tải và giải nén `Dataset.zip` vào `/content/data` (ổ đĩa local của runtime để đọc nhanh), và gắn kết thư mục lưu trữ lâu dài tại `MyDrive/law-chatbot/`.

## Chạy ở máy Local (Phát triển, Unit Test, EDA)

```bash
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -e ".[dev]"            # thêm ".[rag,dev]" nếu cần chạy model ở local
python scripts/make_splits.py         # tạo data/processed/res_{dev,test}.csv (seed=42)
pytest                                # chạy bộ unit test
```

## Biên dịch báo cáo LaTeX

```bash
cd report && tectonic -o build main.tex   # xuất ra report/build/main.pdf
```

## Chuẩn tái lập thực nghiệm (Reproducibility)

- **Tập đánh giá cố định (`SEED = 42`)**: `dev = 100` câu dùng để tinh chỉnh; `test = 200` câu chỉ chạy một lần cho kết quả báo cáo cuối cùng.
- **So sánh công bằng**: Độ đo `Cosine_Similarity` luôn được tính bằng mô hình `keepitreal/vietnamese-sbert` (như baseline) cho mọi thí nghiệm, kể cả khi hệ thống dùng mô hình embedding khác để truy hồi.
- **Cấu hình hoá**: Mọi siêu tham số của thí nghiệm đều được định nghĩa trong `configs/*.yaml`.
