# Kế hoạch dự án law-chatbot (RAG Assignment)

## 1. Tóm tắt yêu cầu (từ `RAG_Assignment.pdf`)

| Hạng mục | Nội dung |
|---|---|
| Mục tiêu | Xây hệ thống hỏi đáp pháp luật tiếng Việt bằng RAG, **cải thiện so với baseline** |
| Ràng buộc | Embedding tự chọn; **LLM < 4B tham số**; đánh giá trên **≥ 100 cặp QA** (phải ghi rõ số lượng) |
| Dữ liệu | ~16.440 file `.txt` văn bản pháp luật (`Dataset.zip` trên Drive) + RES ~2.745 cặp QA ([RES.xlsx](file:///Users/ntphong8/Public/paul-private/law-chatbot/RAG-assignment/RES.xlsx)) |
| Metrics | Cosine Similarity, Jaccard, Token Overlap, BLEU (đơn giản hoá), ROUGE-L |
| Chấm điểm | Cải thiện so với baseline **3đ** · Demo **2đ** · Báo cáo **5đ** (EDA 1đ, phương pháp + kết quả 3đ, trình bày 1đ) |

## 2. Những gì phát hiện được khi đọc baseline & dữ liệu

**Baseline** ([Baseline.ipynb](file:///Users/ntphong8/Public/paul-private/law-chatbot/RAG-assignment/Baseline.ipynb)): chunk 2000 ký tự / overlap 50 → 176.506 chunk; `keepitreal/vietnamese-sbert` (768 chiều) + FAISS; top‑k=5; LLM `Qwen/Qwen1.5-1.8B`; chỉ chạy `df.head(30)`.

**Điểm yếu cụ thể của baseline (cũng là cơ hội cải thiện):**
1. **Mất cấu trúc văn bản**: `lower()` + xoá `\n` → mất ranh giới "Điều/Khoản/Điểm", tiêu đề, số hiệu văn bản. Metadata = `{}` (không biết chunk thuộc văn bản nào).
2. **Chunk quá dài so với embedding**: 2000 ký tự (~400–500 từ) trong khi vietnamese-sbert chỉ nhận tối đa ~256 token → phần lớn chunk bị **cắt cụt khi embed**.
3. **Embedding yếu**, chỉ dense search, không có BM25/hybrid, không rerank.
4. **LLM là base model** (không phải instruct/chat), `HuggingFacePipeline` mặc định trả về cả prompt (`return_full_text`), `max_new_tokens=256` quá ngắn.
5. **Prompt yêu cầu "trả lời ngắn gọn"** trong khi đáp án chuẩn dài trung bình 351 từ → bị phạt bởi BLEU brevity penalty, Token Overlap, ROUGE-L recall.

**Đặc điểm RES dataset (thống kê nhanh):**
- 2.745 câu hỏi; câu hỏi trung bình ~31 từ; **đáp án trung bình ~351 từ (median 308, max 2.084)**.
- Đáp án có văn phong cố định: *"Căn cứ tại khoản X Điều Y Thông tư 50/2024/TT-NHNN quy định… như sau: - … + …"*.
- Có cột **`Số hiệu VBPL (Trích xuất)`** (ví dụ `50/2024/TT-NHNN`) → dùng làm **nhãn để đánh giá retrieval** (Hit@k/MRR theo số hiệu văn bản) mà không cần chạy LLM.
- Sheet 2: 1.311 văn bản được trích dẫn, tập trung mạnh (`52/2024/NĐ-CP` 146 lần, `17/2024/TT-NHNN` 86 lần…), nhiều về ngân hàng/tài chính.

> [!IMPORTANT]
> Metric Cosine dùng chính biến `embeddings` của hệ thống. Nếu đổi embedding model mà không cố định embedding cho metric thì so sánh **không công bằng**. Kế hoạch: luôn tính Cosine bằng `keepitreal/vietnamese-sbert` (như baseline), và báo cáo thêm bằng một embedding mạnh hơn làm tham khảo.

## 3. Kiến trúc đề xuất

```mermaid
flowchart LR
    subgraph Offline["1. Pha lập chỉ mục (Offline Indexing — chỉ 16.439 văn bản)"]
        A["16.439 file .txt<br/>(Kho văn bản export_1)"] --> B["Làm sạch + trích metadata<br/>(số hiệu, loại VB, tiêu đề)"]
        B --> C["Chunk theo cấu trúc<br/>Chương / Điều / Khoản"]
        C -- "lưu vector vào" --> D1[("Dense Index<br/>(FAISS)")]
        C -- "lưu từ khoá vào" --> D2[("Sparse Index<br/>(BM25 + pyvi)")]
    end

    subgraph Online["2. Pha truy vấn (Online Querying — với từng câu hỏi)"]
        Q["Câu hỏi của người dùng<br/>(hoặc câu hỏi đánh giá từ RES)"] --> P["Tiền xử lý câu hỏi<br/>(embed câu hỏi + tách từ + trích số hiệu VB)"]
        P -- "truy vấn top-N" --> D1 & D2
        D1 & D2 -- "danh sách chunk ứng viên" --> F["Hybrid fusion (RRF)<br/>+ ưu tiên theo số hiệu VB"]
        F --> R["Reranker cross-encoder<br/>top-50 → top-k"]
        R --> G["Ghép ngữ cảnh có trích dẫn<br/>(Số hiệu VB + Điều)"]
        G --> L["LLM instruct < 4B<br/>prompt văn phong 'Căn cứ…'"]
        L --> O["Câu trả lời"]
    end
```

### Lựa chọn thành phần (ứng viên để thử nghiệm)

| Thành phần | Baseline | Ứng viên |
|---|---|---|
| Chunking | 2000 ký tự cố định | Theo **Điều** (tách tiếp theo Khoản nếu dài), prefix "Tên VB + số hiệu + Điều" vào mỗi chunk, 300–512 token |
| Embedding | vietnamese-sbert | `bkai-foundation-models/vietnamese-bi-encoder`, `BAAI/bge-m3`, `AITeamVN/Vietnamese_Embedding`, `intfloat/multilingual-e5-base` |
| Sparse | — | BM25 (`rank_bm25`/`bm25s`) + tách từ `pyvi`/`underthesea` |
| Fusion | — | Reciprocal Rank Fusion, có trọng số |
| Reranker | — | `BAAI/bge-reranker-v2-m3`, `AITeamVN/Vietnamese_Reranker`, `itdainb/PhoRanker` |
| LLM (<4B) | Qwen1.5-1.8B (base) | `Qwen2.5-3B-Instruct` (ưu tiên), `Qwen2.5-1.5B-Instruct`, `Llama-3.2-3B-Instruct`, `gemma-2-2b-it` |
| Inference | HF pipeline | vLLM (nếu có GPU) hoặc HF `generate` + chat template, greedy |

## 4. Cấu trúc repo dự kiến

```
law-chatbot/
├── RAG-assignment/            # đề bài, baseline, RES (giữ nguyên)
├── data/                      # (gitignore) raw/, processed/, indexes/
├── configs/                   # baseline.yaml, exp_*.yaml
├── src/lawrag/
│   ├── data/                  # loader, cleaner, metadata extractor
│   ├── chunking/              # fixed_size.py, legal_structure.py
│   ├── index/                 # dense_faiss.py, bm25.py
│   ├── retrieval/             # hybrid.py, rerank.py, doc_filter.py
│   ├── generation/            # llm.py, prompts.py
│   ├── eval/                  # metrics.py (sao y công thức baseline), retrieval_metrics.py
│   └── pipeline.py
├── scripts/                   # build_index.py, run_eval.py, eda.py
├── notebooks/                 # 01_eda, 02_baseline_repro, 03_experiments, demo_colab
├── app/                       # demo Gradio
├── results/                   # CSV metrics từng thí nghiệm + bảng tổng hợp
├── report/                    # báo cáo (LaTeX/Markdown) + figures
└── requirements.txt / README.md
```

## 4b. Môi trường phát triển: Local IDE + Colab GPU

Nguyên tắc: **"notebook mỏng, package dày"**. Toàn bộ logic nằm trong `src/lawrag` (quản lý bằng git), còn notebook Colab chỉ dùng để gọi hàm và hiển thị kết quả.

```mermaid
flowchart LR
    L["Máy local (IDE)<br/>viết code, test nhỏ"] -- "git push" --> GH["GitHub repo (private)"]
    GH -- "git clone / pull<br/>pip install -e ." --> C["Colab runtime (GPU)<br/>/content/law-chatbot"]
    D["Google Drive<br/>data, index, kết quả"] -- "mount" --> C
    C -- "lưu index, CSV kết quả" --> D
```

| Thành phần | Nơi lưu | Ghi chú |
|---|---|---|
| Code | GitHub → clone vào `/content/law-chatbot` | `pip install -e .` + `%autoreload 2` để sửa xong là chạy được ngay |
| Dataset.zip | Drive, file ID `1bBJmW2ymbKhIbvjzSI0jbLreHUG-JBPx` | Tải bằng `gdown` theo ID (hoặc copy qua Drive đã mount), **giải nén vào `/content/data`** vì đọc 16k file nhỏ trực tiếp từ Drive rất chậm |
| Chunks, embeddings, FAISS/BM25 index | `MyDrive/law-chatbot/artifacts/` | Build một lần, chia shard và có checkpoint để chạy tiếp được khi mất kết nối |
| Kết quả eval | `MyDrive/law-chatbot/results/` | Mỗi thí nghiệm 1 CSV, ghi từng câu để có thể resume |
| Model HF | `/content/hf_cache` (mặc định) | Tải từ HF trên Colab nhanh; chỉ cache lên Drive nếu model lớn |
| Secrets | Colab Secrets (`HF_TOKEN`, `GH_TOKEN`) | Không commit token |
| Dependencies | `requirements.txt` / `pyproject.toml` | **Không pin torch** (dùng bản Colab có sẵn); pin langchain, faiss, sentence-transformers |

- Đường dẫn lấy từ config/biến môi trường (`LAWRAG_DATA`, `LAWRAG_ARTIFACTS`), tự nhận biết đang chạy Colab hay local.
- Ở local: chạy unit test, EDA và pipeline trên **sub-corpus nhỏ** (CPU/MPS). Trên Colab: build index full, chạy eval.
- GPU T4 không hỗ trợ bf16 → dùng fp16. Qwen2.5-3B-Instruct ở fp16 tốn ~7 GB, vừa với T4 16 GB.
- Có thể dùng thêm **extension Google Colab cho VS Code** để chạy notebook local trên kernel Colab, nhưng vẫn phải clone repo lên runtime.

### Chiến lược GPU (Google AI Pro → Colab compute units)

| GPU | Dùng cho | Lý do |
|---|---|---|
| **L4 (24 GB, có bf16)** — mặc định | Thí nghiệm hằng ngày: retrieval eval, rerank, sinh câu trả lời trên tập dev | Tốn ít compute unit, đủ chạy vLLM với Qwen2.5-3B-Instruct ở bf16 |
| **A100** — chỉ khi cần | Embed lại full corpus (~200k chunk) với embedding nặng (bge-m3), chạy eval cuối trên tập test | Nhanh hơn nhiều, nhưng tốn compute unit gấp vài lần |
| T4 / CPU | Debug, EDA, xử lý dữ liệu không cần GPU | Tiết kiệm compute unit |

- Ngắt runtime ngay khi xong việc, vì GPU vẫn trừ compute unit khi để không. Theo dõi số dư ở mục *Resources*.
- Baseline embed hết **1h44** chủ yếu do code kém hiệu quả: mỗi batch bị embed **2 lần**, vì `from_texts`/`add_texts` tự embed lại. Viết lại theo hướng embed một lần, fp16/bf16, batch lớn, thì trên L4/A100 ước tính chỉ còn khoảng chục phút.
- LLM: **Qwen3-4B bị loại** vì ≈4.0B tham số, không thoả điều kiện "< 4B". Ứng viên chính là Qwen2.5-3B-Instruct, phương án dự phòng là Qwen2.5-1.5B-Instruct / Llama-3.2-3B-Instruct.

## 5. Các giai đoạn thực hiện

### Giai đoạn 0 — Chuẩn bị môi trường & dữ liệu ✅ (21/11)
- Đã xong: khung repo, `pyproject.toml`, `config.py` (tự nhận Colab/local), port metrics + 8 unit test chạy pass, `notebooks/00_colab_setup.ipynb`, khung `report/` (biên dịch được bằng tectonic), dataset đã tải về local (`data/raw/export_1`, 16.439 file, 428,5 MB).
- Splits: `data/processed/res_{dev,test}.csv` (dev 100 / test 200, seed 42).
- Ghi chú cho GĐ1:
  - **772/2.745 câu (28%) không có số hiệu VBPL** ("Không trích xuất được"), nên Hit@k chỉ tính được trên phần còn lại.
  - Tên file ≈ số hiệu văn bản (`/` → `_`), có thể dùng làm metadata.
  - File text bị **xuống dòng cứng giữa câu**, cần nối lại khi làm sạch.
- Tải `Dataset.zip` (Drive), xuất RES sang `res.csv`; `requirements.txt`; cấu hình chạy được cả **Colab (GPU)** lẫn local.
- Cố định **tập đánh giá**: chọn ngẫu nhiên có seed, ví dụ **dev = 100** câu (để tinh chỉnh) và **test = 200** câu (chỉ chạy để báo cáo) → tránh overfit prompt, thoả yêu cầu ≥100.

### Giai đoạn 1 — EDA (phục vụ mục báo cáo 1đ) ✅ (21/11)
- Corpus (16.439 file): trung bình 4.188 từ (median 2.578, max 174.697); 73,34% có tiêu đề "Điều X." (80.210 Điều), 96,79% bị ngắt dòng cứng giữa cụm từ; 53,5% là Quyết định (QĐ).
- RES (2.745 câu): câu hỏi trung bình 30,6 từ, đáp án trung bình 350,9 từ (78,91% > 200 từ); 92,24% trích dẫn Điều; khôi phục được căn cứ pháp lý cho 682/772 câu bị thiếu nhãn ở cột Excel (nâng tổng số câu có nhãn lên 2.655/2.745 = 96,72%, ứng với 573 văn bản khác nhau).
- **Độ phủ của kho văn bản**: chỉ có **15 văn bản** (tương ứng **75/2.745 câu hỏi = 2,73%**) trong RES có mặt trong `export_1` do sự lệch phân bố lĩnh vực/thời gian (RES tập trung vào Thông tư NHNN & Luật TCTD 2024–2025 chưa được crawl vào `export_1`). Khớp số hiệu thô cho 19 văn bản / 79 câu, nhưng số hiệu không có năm (`145/QĐ-TTg`…) và số hiệu UBND/HĐND bị dùng lại, nên phải kiểm tra năm/địa phương ban hành trong header (`match_citation`).
- Tập đo Hit@k/MRR@k cho Retrieval: `res_covered.csv` (**69 câu**, loại các câu thuộc `test`) dùng để tinh chỉnh; `res_covered_test.csv` (**6 câu** thuộc `test`) đóng băng, chỉ báo cáo cuối cùng cùng `test`. `dev` (100 câu) và `test` (200 câu) dùng cho đánh giá End-to-End QA.
- **Đóng băng `eval_v2` trước E0**: nhãn RES và 4 tập được cố định ở `configs/eval_v2.json` (tag `eval-v2`; `eval_v1` bị thay trước E0). Code hệ thống không đọc RES; bảng tên luật → số hiệu cho E5 tạo từ kho văn bản. Thống kê thiết kế (độ dài, văn phong) lấy từ 2.545 câu không thuộc `test`.

### Giai đoạn 2 — Tái lập baseline & khung đánh giá ✅ (21/11 — Code & Mục 3 Báo cáo hoàn tất)
- Đã cài đặt đầy đủ: `lawrag/eval/retrieval_metrics.py` (Hit@k, MRR@k, Recall@k), `lawrag/chunking/fixed_size.py`, `lawrag/index/dense_faiss.py` (loại bỏ lỗi embed 2 lần của Baseline và hỗ trợ shard checkpoint), `lawrag/generation/llm.py` & `prompts.py`, `lawrag/eval/runner.py` (checkpoint từng câu hỏi), CLI `scripts/build_index.py` & `scripts/run_eval.py`, và notebook [`notebooks/02_baseline_repro.ipynb`](../notebooks/02_baseline_repro.ipynb).
- Khai báo 2 cấu hình để minh bạch lỗi `return_full_text=True` của `Baseline.ipynb`: **E0** (`configs/e0_baseline.yaml` — giữ nguyên hành vi gốc trả về cả prompt) và **E0b** (`configs/e0b_baseline_clean.yaml` — chỉ lấy phần token sinh mới).
- Đã viết hoàn chỉnh Mục 3 của báo cáo LaTeX (`report/sections/03_baseline.tex`).

### Giai đoạn 3 — Cải thiện retrieval (đánh giá nhanh bằng Hit@k, không cần LLM) ✅ (25/11 — Code & Notebook sẵn sàng; đã có benchmark BM25 local)
| ID | Thay đổi | Kỳ vọng |
|---|---|---|
| E1 | Giữ nguyên case/xuống dòng + metadata + chunk theo Điều | Chunk có nghĩa trọn vẹn, không bị cắt khi embed |
| E2 | So sánh 3–4 embedding model | Chọn model có Hit@5 cao nhất |
| E3 | Hybrid BM25 + dense (RRF) | Tăng recall với số hiệu, thuật ngữ chính xác |
| E4 | Reranker top‑50 → top‑k (k ∈ {3,5,8}) | Tăng precision ngữ cảnh |
| E5 | Nhận diện số hiệu VB trong câu hỏi → lọc/boost | Tăng mạnh với câu hỏi nêu tên văn bản |

### Giai đoạn 4 — Cải thiện generation & tích hợp ngữ cảnh ✅ (25/11 — Code, Configs E6–E9, `pipeline.py` & Notebook sẵn sàng)
| ID | Thay đổi | Kỳ vọng |
|---|---|---|
| E6 | Instruct LLM + chat template + chỉ lấy phần sinh mới | Câu trả lời sạch, đúng ngữ cảnh |
| E7 | Prompt theo văn phong đáp án ("Căn cứ … Điều … quy định như sau: …"), 1‑shot | Tăng BLEU/ROUGE-L/Token overlap |
| E8 | Điều chỉnh độ dài (`max_new_tokens` ~ 512–1024) bám độ dài đáp án | Giảm brevity penalty |
| E9 | Sắp xếp/nén ngữ cảnh (đặt chunk tốt nhất đầu/cuối, loại trùng lặp), gắn nhãn nguồn | Giảm "lost in the middle" |

Mỗi thí nghiệm **chỉ đổi 1 yếu tố**, lưu CSV vào `results/`, tổng hợp thành bảng ablation + biểu đồ.

### Giai đoạn 5 — Demo (2đ) ✅ (26/11 — `app/gradio_app.py` & `notebooks/05_demo_colab.ipynb` sẵn sàng)
- Notebook Colab "chạy một lần là xong" (tải index đã build sẵn từ Drive) + giao diện **Gradio**: hiển thị câu trả lời, nguồn trích dẫn (tên VB, Điều), các đoạn ngữ cảnh.
- Bộ 5–10 câu hỏi mẫu (trong RES + ngoài RES).

### Giai đoạn 6 — Báo cáo (5đ) ✅ (29/11 — Hoàn tất toàn bộ báo cáo PDF & thực nghiệm E0→E9)
- Đã chạy xong toàn bộ chuỗi thực nghiệm E0 → E9 trên Google Colab GPU L4, chốt hệ thống đứng đầu trên `dev` là **E8 (`configs/e8_max_tokens.yaml`)** và đánh giá 1 lần trên tập đóng băng `test` (200 câu) cùng `covered_test` (6 câu).
- Xuất tự động 4 bảng `booktabs` và biểu đồ `ablation_progression.pdf` qua `scripts/make_tables.py`; viết hoàn chỉnh toàn bộ 8 mục báo cáo (`00_tom_tat.tex` → `07_huong_dan_chay.tex`), biên dịch sạch `report/build/main.pdf` bằng `tectonic`.
- Rà soát sau khi hoàn tất (29/11): thêm `scripts/analyze_results.py` (khoảng tin cậy bootstrap ghép cặp, tỉ lệ câu trả lời nêu số hiệu ngoài ngữ cảnh, đếm câu chuyển ngôn ngữ, mức kích hoạt của E5), sinh `report/tables/significance.tex` và `citation_support.tex`; thêm Mục 8 *Kết luận và hạn chế* (`08_ket_luan.tex`); sửa các khẳng định không được số liệu ủng hộ (E5 không đổi xếp hạng, E8/E9 chênh lệch không có ý nghĩa thống kê, giải thích qid 106 và 1357).

## 6. Kế hoạch kiểm chứng
- Mọi kết quả so sánh trên **cùng tập test cố định**, cùng code metric, Cosine dùng cùng một embedding.
- Retrieval: Hit@1/5/10, MRR theo `Số hiệu VBPL`.
- Generation: 5 metrics của đề + kiểm tra thủ công ~20 câu (đúng căn cứ pháp lý? có bịa không?).
- Demo được chạy lại từ đầu trên Colab sạch trước khi nộp.

## 7. Rủi ro & phương án

| Rủi ro | Phương án |
|---|---|
| Embed lại 176k+ chunk tốn nhiều giờ trên Colab T4 | fp16, batch lớn, lưu cache embedding lên Drive theo shard; có thể thử nghiệm trước trên **sub-corpus** chứa văn bản được RES trích dẫn + nhiễu ngẫu nhiên, rồi mới build full |
| Corpus không chứa đủ văn bản được trích dẫn | Đo độ phủ ở EDA, báo cáo riêng metric trên tập "có trong corpus" |
| LLM 3B dài dòng/bịa | Prompt chặt, greedy, few‑shot, giới hạn theo ngữ cảnh có trích dẫn |
| Quá khớp prompt với tập test | Tách dev/test ngay từ đầu |
| GPU Colab bị giới hạn phiên | Checkpoint kết quả eval theo từng câu, resume được |

## 8. Các quyết định đã chốt

1. **Môi trường tính toán**: Colab, dùng compute units từ gói Google AI Pro, L4 mặc định + A100 khi cần (mục 4b).
2. **Dữ liệu**: `Dataset.zip` nằm trên Drive (file ID `1bBJmW2ymbKhIbvjzSI0jbLreHUG-JBPx`). Trên Colab tải bằng `gdown`. Muốn làm EDA ở local thì tải một bản về `data/raw/` (thư mục này đã gitignore).
3. **Deadline**: 30/11 12:00 AM, tính là **29/11 23:59**. **Làm một mình**, nên timeline ở mục 10 đi tuần tự từng bước, không chia việc song song.
4. **Báo cáo**: tiếng Việt, LaTeX (mục 9).
5. **LLM**: chỉ dùng mô hình < 4B cho toàn bộ pipeline. Không dùng API ngoài (Gemini…) để tránh rủi ro khi chấm.

## 9. Báo cáo LaTeX (tiếng Việt)

- **Biên dịch**: XeLaTeX qua **`tectonic`** (đã có sẵn trên máy, tự tải package khi cần), dùng `fontspec` với font hỗ trợ tiếng Việt (TeX Gyre Termes / Times New Roman) + `babel[vietnamese]`. Overleaf là phương án dự phòng (chọn compiler XeLaTeX).
- **Cấu trúc thư mục**:
  ```
  report/
  ├── main.tex              # preamble, trang bìa, \input các section
  ├── sections/
  │   ├── 01_gioi_thieu.tex
  │   ├── 02_du_lieu.tex          # EDA (1đ)
  │   ├── 03_baseline.tex         # tái lập + phân tích điểm yếu
  │   ├── 04_phuong_phap.tex      # các cải tiến (3đ)
  │   ├── 05_thuc_nghiem.tex      # bảng ablation, dev/test, retrieval + generation
  │   ├── 06_phan_tich_loi.tex    # ví dụ đúng/sai, hạn chế
  │   └── 07_huong_dan_chay.tex   # reproducibility + demo
  ├── figures/              # biểu đồ do script sinh ra
  ├── tables/               # bảng .tex sinh tự động từ results/*.csv
  └── refs.bib
  ```
- **Tự động hoá**: script `scripts/make_tables.py` đọc `results/*.csv` → xuất bảng LaTeX (`booktabs`) và biểu đồ PDF; `scripts/analyze_results.py` đọc kết quả từng câu → xuất bảng khoảng tin cậy và bảng mức bám ngữ cảnh. Như vậy chạy lại thí nghiệm thì báo cáo cập nhật theo, không phải chép số bằng tay.
- Viết báo cáo **song song** với thí nghiệm, không dồn hết vào cuối.

## 10. Timeline (21/11 → hạn 29/11 23:59)

| Ngày | Công việc | GPU | Đầu ra |
|---|---|---|---|
| **T7 21/11** (tối) | GĐ0: dựng khung repo, `pyproject`, config, notebook setup Colab, upload data lên Drive | — | Repo chạy được `pip install -e .` |
| **CN 22/11** | GĐ1 EDA (local) + GĐ2: port metrics, chọn dev/test, tái lập baseline **E0** | T4/L4 | `results/E0_*.csv`, figures EDA, khung `report/` + mục 2 |
| **T2 23/11** | E1 chunk theo Điều + metadata; E2 embed corpus với 2–3 embedding model, đo Hit@k | **A100** (embed) | Index trên Drive, bảng Hit@k |
| **T3 24/11** | E3 hybrid BM25+RRF, E4 reranker, E5 lọc theo số hiệu → **chốt cấu hình retrieval** | L4 | Bảng ablation retrieval, mục 4 (retrieval) |
| **T4 25/11** | E6 LLM instruct + vLLM, E7 prompt văn phong "Căn cứ…", E8 độ dài | L4 | Bảng ablation generation (dev) |
| **T5 26/11** | E9 sắp xếp/nén ngữ cảnh; chốt cấu hình; **chạy test set** cho E0 và hệ thống cuối | L4/A100 | Bảng kết quả cuối — **đóng băng thí nghiệm** |
| **T6 27/11** | GĐ5 demo: Gradio + notebook demo Colab; phân tích lỗi | L4 | Demo chạy được, mục 6 |
| **T7 28/11** | Viết hoàn chỉnh báo cáo (phương pháp, thực nghiệm, hình/bảng) | — | Bản nháp PDF đầy đủ |
| **CN 29/11** | **Dự phòng**: chạy lại demo trên Colab sạch, soát lỗi, đóng gói nộp trước 23:59 | — | Bản nộp cuối |

> [!WARNING]
> Mốc nguy hiểm nhất là **23/11** (embed full corpus). Nếu trễ, cắt bớt số embedding model so sánh (giữ 1 model mạnh + baseline) thay vì lùi cả timeline.
