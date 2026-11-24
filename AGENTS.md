# AGENTS.md — Quy tắc làm việc cho AI Agent trong dự án `law-chatbot`

Khi thực hiện bất kỳ thay đổi nào trong repository này, Agent cần tuân thủ các quy tắc sau để chủ dự án dễ dàng theo dõi tiến độ và đảm bảo chuẩn tái lập nghiên cứu khoa học (ML Reproducibility Standards):

1. **Cập nhật tài liệu trong repo (`docs/`)**:
   - Không chỉ lưu kế hoạch ở thư mục ẩn bên ngoài workspace. Mọi thay đổi về kế hoạch phải được đồng bộ vào [`docs/PLAN.md`](docs/PLAN.md).
   - Sau mỗi giai đoạn hoặc thí nghiệm, phải cập nhật trạng thái checklist và bảng kết quả trong [`docs/PROGRESS.md`](docs/PROGRESS.md).

2. **Tính tái lập & Công bằng trong thực nghiệm (Reproducibility & Fair Comparison)**:
   - Mọi thí nghiệm đều khai báo qua file cấu hình trong `configs/*.yaml` và đặt seed cố định qua `lawrag.seed.seed_everything(42)`.
   - **Không chạm vào tập `test` (200 câu)** trong quá trình tinh chỉnh; mọi lựa chọn mô hình/siêu tham số thực hiện trên tập `dev` (100 câu).
   - Công thức 5 độ đo đánh giá trong `src/lawrag/eval/metrics.py` được giữ nguyên văn như `Baseline.ipynb`. Độ đo `Cosine_Similarity` luôn dùng vector từ `keepitreal/vietnamese-sbert` (`METRIC_EMBEDDING_MODEL`) bất kể hệ thống dùng retriever nào.
   - Ràng buộc đề bài: LLM sinh câu trả lời bắt buộc có **dưới 4 tỷ tham số (< 4B)**; không dùng API LLM thương mại.
   - **Nhãn và các tập đánh giá đã đóng băng** ở [`configs/eval_v2.json`](configs/eval_v2.json) (git tag `eval-v2`), trước khi chạy bất kỳ hệ thống nào. (`eval_v1` bị thay thế trước E0 do còn sót nhãn cắt cụt; giữ lại để đối chiếu.) `tests/test_eval_freeze.py` sẽ báo lỗi nếu code làm thay đổi nhãn RES hoặc thành phần các tập `dev`/`test`/`covered`/`covered_test`. Không sửa nhãn sau khi đã có kết quả thí nghiệm; nếu buộc phải sửa, tạo phiên bản mới (đổi `EVAL_VERSION` trong `lawrag/data/res.py`, chạy `scripts/freeze_eval.py`), chạy lại **mọi** thí nghiệm và ghi rõ trong báo cáo.
   - **Tách code hệ thống khỏi dữ liệu đánh giá.** Code của hệ thống RAG (`src/lawrag/chunking/`, `index/`, `retrieval/`, `generation/`, và `app/` nếu có) không được import `lawrag.data.res` hay `lawrag.data.labels`, và không đọc `RES.xlsx` hay các file `res_*.csv`. `lawrag.data.labels` chứa các bảng và quy tắc làm sạch nhãn (`NAMED_LAW_ALIASES`, `LAW_TITLE_VARIANTS`, `match_citation`...) được xây bằng cách đọc đáp án RES, chỉ dùng cho phía đánh giá. Code hệ thống được dùng `lawrag.data.corpus` (chỉ dựa trên kho văn bản, ví dụ `extract_doc_numbers`). Mọi bảng tra cứu hệ thống dùng lúc chạy (ví dụ tên luật → số hiệu cho E5) phải được tạo tự động từ kho văn bản `export_1`. Câu hỏi chỉ được đưa vào hệ thống qua runner đánh giá. `tests/test_system_boundary.py` kiểm tra quy tắc này.
   - **Thống kê dùng để ra quyết định thiết kế** (độ dài đáp án → `max_new_tokens`, văn phong → *prompt*, ví dụ mẫu trong *prompt*) chỉ lấy từ các câu RES **không thuộc** `test` (`design_stats_excluding_test` trong `eda_summary.json`).

3. **Kiểm chứng & Git**:
   - Chạy `.venv/bin/pytest` trước khi commit.
   - Không bao giờ commit dữ liệu thô (`data/`), index/model (`artifacts/`), môi trường ảo (`.venv/`) hay khoá bí mật (`.env`).

4. **Văn phong báo cáo (`report/`)**:
   Báo cáo phải đọc như một người viết, không như văn bản do AI sinh ra. Áp dụng cho mọi file `.tex` trong `report/`; nên áp dụng cả cho `docs/`.

   - **Thuật ngữ: chọn một ngôn ngữ, không viết kiểu "tiếng Việt (tiếng Anh)".**
     - Thuật ngữ đã có từ tiếng Việt quen dùng thì viết tiếng Việt: *độ phủ*, *lệch phân bố*, *truy hồi*, *xếp hạng lại*, *tập phát triển*.
     - Thuật ngữ mà giới làm NLP ở Việt Nam vẫn dùng nguyên tiếng Anh thì giữ tiếng Anh, in nghiêng ở lần đầu: *chunk*, *embedding*, *reranker*, *prompt*, BM25, Hit@k, MRR.
     - Nếu cần đối chiếu tiếng Anh, ghi **một lần** ở lần xuất hiện đầu tiên (hoặc trong bảng thuật ngữ), không lặp lại ở tiêu đề mục, chú thích hình hay các lần sau.
     - Ví dụ: ~~"Phân tích độ phủ (Corpus Coverage) và sự lệch phân bố (Distribution Shift)"~~ → "Độ phủ của kho văn bản và lệch phân bố"; ~~"Khám phá và hiểu dữ liệu (Exploratory Data Analysis)"~~ → "Khám phá dữ liệu".
   - **Tránh dấu hiệu văn AI:**
     - Không dùng câu mở đầu hay đánh giá sáo rỗng: "Một bước quan trọng thường bị bỏ qua…", "phát hiện đặc biệt quan trọng", "có ý nghĩa quyết định", "toàn diện", "đáng chú ý là", "không chỉ… mà còn…", "Tóm lại," ở cuối mỗi đoạn.
     - Không dùng tính từ phóng đại khi số liệu đã đủ nói ("rất dài", "hoàn toàn", "cực kỳ"). Viết con số thay cho tính từ.
     - Không in đậm tràn lan: mỗi mục tối đa vài chỗ in đậm, chỉ cho kết quả chính.
     - Không liệt kê gượng ép cho đủ ba ý, không gạch đầu dòng khi một đoạn văn liền mạch đọc tốt hơn.
     - Không lạm dụng dấu gạch ngang dài (—, --) để chêm ý; tách thành câu riêng.
     - Không emoji, không hộp "Lưu ý/Quan trọng" kiểu Markdown.
   - **Câu văn:** câu ngắn, mỗi câu một ý, ưu tiên chủ ngữ rõ ràng; xưng "chúng tôi" nhất quán. Nêu kết quả trước, giải thích sau.
   - **Số liệu:** mọi con số phải truy được về script hoặc file kết quả (`scripts/*.py`, `data/processed/eda_summary.json`, `results/*.csv`). Dùng định dạng số tiếng Việt nhất quán: dấu phẩy thập phân, dấu chấm hàng nghìn (`2,73%`, `16.439`).
   - **Trước khi commit** một thay đổi trong `report/`: đọc lại đoạn vừa viết theo danh sách trên, và biên dịch thử (`cd report && tectonic -X compile main.tex --outdir build`) để chắc bảng/hình không tràn lề.
