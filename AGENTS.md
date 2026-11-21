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

3. **Kiểm chứng & Git**:
   - Chạy `.venv/bin/pytest` trước khi commit.
   - Không bao giờ commit dữ liệu thô (`data/`), index/model (`artifacts/`), môi trường ảo (`.venv/`) hay khoá bí mật (`.env`).
