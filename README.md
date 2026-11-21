# law-chatbot

Hệ thống hỏi đáp pháp luật tiếng Việt dựa trên **Retrieval-Augmented Generation (RAG)**, cải tiến từ baseline của bài tập [RAG-assignment](RAG-assignment/RAG_Assignment.pdf).

## Cấu trúc

```
RAG-assignment/      đề bài, notebook baseline, RES.xlsx (2.745 cặp QA)
src/lawrag/          package chính
  config.py          đường dẫn tự nhận Colab/local (ghi đè bằng LAWRAG_*)
  data/              load RES, tách dev/test, đọc corpus
  chunking/ index/ retrieval/ generation/
  eval/metrics.py    5 metric sao y baseline (Cosine, Jaccard, Token Overlap, BLEU, ROUGE-L)
scripts/             CLI: make_splits, build_index, run_eval, ...
notebooks/           00_colab_setup + notebook thí nghiệm / demo
tests/               pytest
report/              báo cáo LaTeX tiếng Việt (XeLaTeX)
data/ artifacts/ results/   (gitignored) dữ liệu, index, kết quả
```

## Chạy trên Google Colab (khuyến nghị)

1. Colab ▸ 🔑 Secrets: thêm `HF_TOKEN` (và `GH_TOKEN` nếu repo private).
2. Mở [`notebooks/00_colab_setup.ipynb`](notebooks/00_colab_setup.ipynb) trên Colab (*File ▸ Open notebook ▸ GitHub*), chọn GPU **L4**, chạy toàn bộ.
   Notebook sẽ clone repo, `pip install -e .[rag]`, tải `Dataset.zip` vào `/content/data`, và lưu index/kết quả lên `MyDrive/law-chatbot/`.

## Chạy local (EDA, test, phát triển)

```bash
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -e ".[dev]"            # thêm ".[rag,dev]" nếu cần embedding/LLM
# đặt Dataset.zip vào data/raw/ rồi giải nén
python scripts/make_splits.py         # -> data/processed/res_{dev,test}.csv
pytest
```

## Báo cáo

```bash
cd report && tectonic main.tex        # hoặc Overleaf với compiler XeLaTeX
```

## Đánh giá

- Tập đánh giá cố định (seed 42): **dev = 100** câu để tinh chỉnh, **test = 200** câu chỉ dùng cho kết quả cuối.
- Metric Cosine luôn dùng `keepitreal/vietnamese-sbert` (giống baseline) để so sánh công bằng.
