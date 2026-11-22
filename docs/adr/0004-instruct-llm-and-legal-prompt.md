# ADR-0004: Lựa chọn Instruct LLM `< 4B` (`Qwen2.5-3B-Instruct`), Khuôn mẫu Prompt Pháp lý và Độ dài sinh

* **Status**: Accepted
* **Date**: 2026-11-21
* **Author**: Nguyễn Trung Phong

---

## Context

Đề bài quy định rõ ràng về mô hình sinh: *"students are free to select any LLM with **fewer than 4 billion parameters (< 4B)** that fits their available resources"*.

Qua kiểm tra mã nguồn `Baseline.ipynb` và phân tích thống kê đáp án chuẩn trong `RES.xlsx` (Giai đoạn 1 & 2), chúng tôi phát hiện 3 nút thắt lớn ở tầng Generation của Baseline:
1. **Lỗi rò rỉ toàn bộ Prompt vào câu trả lời (`return_full_text=True`):** Baseline khởi tạo `HuggingFacePipeline.from_model_id("Qwen/Qwen1.5-1.8B", task="text-generation")` mà không đặt `return_full_text=False`. Do đó chuỗi dự đoán chứa lại toàn bộ phần Prompt + 5 đoạn ngữ cảnh (~2.000 từ), làm hỏng các độ đo Precision (`BLEU`, `Jaccard`, `ROUGE-L`).
2. **Sử dụng Base Model chưa qua tinh chỉnh chỉ dẫn (Non-Instruct):** `Qwen/Qwen1.5-1.8B` là mô hình tiền huấn luyện (pretrained base model), không có Chat Template nên thường viết lan man hoặc lặp lại câu hỏi thay vì trả lời trực tiếp.
3. **Bất đối xứng độ dài và văn phong:** Đáp án chuẩn trong `RES.xlsx` có độ dài trung bình **350,9 từ** (trung vị 308 từ, 78,91% dài trên 200 từ), **92,24%** trích dẫn số *"Điều"* và **64,55%** mở đầu bằng khuôn mẫu *"Căn cứ tại/theo [Khoản... Điều... Số hiệu VB] quy định như sau:"*. Trong khi đó, Baseline đặt `max_new_tokens = 256` (~170–180 từ tiếng Việt) và dùng prompt *"Trả lời ngắn gọn"*, khiến câu trả lời bị phạt nặng bởi hệ số phạt độ dài $\text{BP} = \exp(1 - |W_y|/|W_{\hat{y}}|)$ của `BLEU_Score` và làm giảm `Token_Overlap`, `ROUGE_L`.

---

## Alternatives Considered

1. **`Qwen/Qwen3-4B-Instruct`:** Bị loại vì có ~4,02 tỷ tham số, vi phạm ràng buộc nghiêm ngặt **"< 4B parameters"** của đề bài.
2. **`Qwen/Qwen2.5-1.5B-Instruct` hoặc `google/gemma-2-2b-it`:** Nhẹ, chạy nhanh nhưng khả năng tổng hợp các điều khoản pháp lý dài và tuân thủ khuôn mẫu tiếng Việt kém hơn bản 3B.
3. **`Qwen/Qwen2.5-3B-Instruct` (3,09B tham số) (Được chọn làm mô hình chính):** Nằm dưới ngưỡng 4B an toàn, hỗ trợ tiếng Việt xuất sắc, cửa sổ ngữ cảnh rộng (32k tokens) và chạy vừa vặn ở định dạng `bf16`/`fp16` (~6,5 GB VRAM) trên GPU Colab L4 (24 GB) hoặc T4 (16 GB).

---

## Decision

1. **Minh bạch hoá lỗi rò rỉ Prompt qua thực nghiệm E0 vs. E0b:**
   * `E0` (`configs/e0_baseline.yaml`): Giữ `return_new_tokens_only: false` để tái lập đúng 100% code của `Baseline.ipynb`.
   * `E0b` (`configs/e0b_baseline_clean.yaml`): Bật `return_new_tokens_only: true` trên cùng mô hình `Qwen/Qwen1.5-1.8B` để lượng hoá riêng tác động của việc sửa lỗi rò rỉ prompt.
2. **Nâng cấp lên `Qwen/Qwen2.5-3B-Instruct` với Chat Template chuẩn (E6):**
   Sử dụng `tokenizer.apply_chat_template(..., add_generation_prompt=True)` và chỉ giải mã phần token mới sinh (`output_ids[input_len:]`).
3. **Thiết kế Prompt theo văn phong pháp lý chuẩn của `RES` (E7) và gắn nhãn nguồn cho Context (E9):**
   Đưa nhãn `[Tài liệu i | Số hiệu: <doc_id> | Điều <X>]` vào từng đoạn ngữ cảnh và hướng dẫn mô hình mở đầu bằng *"Căn cứ theo [Khoản ... Điều ... Số hiệu văn bản] quy định về ... như sau:"* kèm trình bày chi tiết từng ý (`-`, `+`).
4. **Tăng `max_new_tokens` từ `256` lên `768` (E8):**
   Cho phép mô hình trích dẫn đầy đủ nội dung các khoản/điểm quy định (~300–450 từ), khớp với phân bố độ dài của đáp án chuẩn trong `RES.xlsx`.

---

## Consequences

### Positive
* **Tuân thủ chặt chẽ quy định đề bài (< 4B tham số):** 3,09B < 4,0B.
* **Tăng mạnh cả 5 độ đo:** Khớp văn phong pháp lý và khớp phân bố độ dài giúp giảm thiểu Brevity Penalty của BLEU và nâng cao đồng thời `Token_Overlap`, `Jaccard_Similarity`, `ROUGE_L` và `Cosine_Similarity`.

### Negative / Trade-offs
* Sinh 768 tokens với mô hình 3B mất nhiều thời gian hơn sinh 256 tokens với mô hình 1.8B (~3–5 giây/câu trên GPU L4), được khắc phục bằng cơ chế lưu checkpoint từng câu hỏi trong `src/lawrag/eval/runner.py`.
