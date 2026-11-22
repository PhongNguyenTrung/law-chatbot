# Tài liệu Dự án `law-chatbot` (Documentation Index)

Chào mừng đến với thư mục tài liệu kỹ thuật và nghiên cứu của **`law-chatbot`** — hệ thống hỏi đáp pháp luật tiếng Việt sử dụng Retrieval-Augmented Generation (RAG).

Thư mục `docs/` được tổ chức theo cấu trúc tiêu chuẩn của kỹ thuật phần mềm (Diátaxis Framework & Michael Nygard ADR Standard), tách biệt rõ ràng giữa **Quản lý tiến độ**, **Quyết định kiến trúc (`adr/`)** và **Kiến thức lý thuyết nền tảng (`knowledge/`)**.

---

## Bản đồ Tài liệu (Documentation Map)

```text
docs/
├── README.md                          # Trang chỉ mục này
├── PLAN.md                            # Kế hoạch tổng thể, kiến trúc, thiết kế thí nghiệm (E0-E9) & timeline
├── PROGRESS.md                        # Checklist tiến độ từng giai đoạn & sổ nhật ký kết quả (Ablation Log)
├── adr/                               # Architecture Decision Records (Chuẩn Michael Nygard)
│   ├── README.md                      # Danh mục ADR và trạng thái (Decision Log)
│   ├── 0001-structural-legal-chunking.md       # ADR-0001: Chia đoạn theo cấu trúc Điều/Khoản + Contextual Prefix
│   ├── 0002-modular-hybrid-retrieval.md        # ADR-0002: Truy hồi lai FAISS + BM25s (pyvi) + RRF + Cross-Encoder
│   ├── 0003-fair-evaluation-and-coverage.md    # ADR-0003: Cố định Metric Embedder & Đánh giá phân tầng (covered/dev/test)
│   └── 0004-instruct-llm-and-legal-prompt.md   # ADR-0004: Instruct LLM (<4B) + Prompt văn phong pháp lý & kiểm soát độ dài
└── knowledge/                         # Cẩm nang lý thuyết nền tảng cho học tập & nghiên cứu
    └── rag-foundations.md             # Giải thích từ gốc rễ: Sparse (BM25), Dense (FAISS), RRF, Bi-Encoder vs Cross-Encoder
```

---

## Điều hướng nhanh

### 1. Theo dõi Dự án & Thực nghiệm
* [Kế hoạch triển khai (`PLAN.md`)](PLAN.md): Bức tranh tổng thể, luồng dữ liệu, danh sách thí nghiệm E0–E9 và lịch trình tới 29/11.
* [Bảng theo dõi tiến độ & Kết quả (`PROGRESS.md`)](PROGRESS.md): Checklist từng giai đoạn và bảng ghi điểm Retrieval (`Hit@k, MRR@k`) + Generation (`Cosine, Jaccard, Overlap, BLEU, ROUGE-L`).

### 2. Hồ sơ Quyết định Kiến trúc (`adr/`)
Nếu bạn muốn biết **tại sao (WHY)** hệ thống được thiết kế như vậy và các phương án thay thế nào đã được cân nhắc:
* [Danh mục ADR (`adr/README.md`)](adr/README.md)
* [ADR-0001: Chia đoạn theo cấu trúc Điều/Khoản](adr/0001-structural-legal-chunking.md)
* [ADR-0002: Truy hồi lai mô-đun (`FAISS` + `BM25s/pyvi` + `RRF` + `Reranker`)](adr/0002-modular-hybrid-retrieval.md)
* [ADR-0003: Đánh giá công bằng & Tập kiểm thử phân tầng theo Độ phủ](adr/0003-fair-evaluation-and-coverage.md)
* [ADR-0004: Mô hình sinh Instruct `< 4B` & Khuôn mẫu Prompt Pháp lý](adr/0004-instruct-llm-and-legal-prompt.md)

### 3. Kiến thức Nền tảng & Học tập (`knowledge/`)
Nếu bạn muốn hiểu rõ **bản chất toán học và trực giác (HOW & CONCEPTS)** đằng sau các thuật toán:
* [Nền tảng Lý thuyết RAG (`knowledge/rag-foundations.md`)](knowledge/rag-foundations.md): Giải thích trực quan về Sparse Vector, Inverted Index, công thức BM25, tách từ tiếng Việt `pyvi`, Dense Vector, thuật toán FAISS, công thức RRF và sự khác biệt giữa Bi-Encoder với Cross-Encoder Reranker.
