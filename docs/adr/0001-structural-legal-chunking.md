# ADR-0001: Chia đoạn văn bản theo cấu trúc Điều/Khoản kèm Contextual Prefix

* **Status**: Accepted
* **Date**: 2026-11-21
* **Author**: Nguyễn Trung Phong

---

## Context

Trong hệ thống Baseline (`Baseline.ipynb`), toàn bộ 16.439 tệp văn bản pháp luật được tiền xử lý bằng lệnh `content.replace("\n", " ").lower().strip()` rồi cắt thành các đoạn cố định `chunk_size = 2000` ký tự (`chunk_overlap = 50`), tạo ra 176.506 chunks với `metadata = {}`.

Phân tích dữ liệu (EDA) ở Giai đoạn 1 chỉ ra 3 lỗi nghiêm trọng của cách làm này:
1. **Hiện tượng cắt cụt ngầm (Silent Truncation):** Mô hình embedding `keepitreal/vietnamese-sbert` (dựa trên PhoBERT) có chiều dài ngữ cảnh tối đa chỉ **256 subword tokens** (~160–180 từ tiếng Việt). Trong khi đó, một đoạn 2.000 ký tự chứa ~420–450 từ. Do đó **hơn 60% nội dung phía sau của mỗi chunk bị bộ tokenizer cắt bỏ hoàn toàn** trước khi tính vector.
2. **Phá vỡ đơn vị ngữ nghĩa pháp lý:** Có **73,34%** (12.057/16.439) văn bản có tiêu đề *"Điều X."* (tổng cộng 80.210 Điều) và **81,03%** có cấu trúc Khoản, nhưng **96,79%** tệp bị ngắt dòng cứng (`\n`) ngay giữa cụm từ. Việc xoá toàn bộ `\n` và cắt cố định 2.000 ký tự làm một Điều luật bị xé lẻ hoặc ghép lẫn lộn nhiều Điều không liên quan vào chung một vector.
3. **Mất ngữ cảnh nguồn (Context Orphanage):** Khi một chunk nằm ở giữa văn bản (ví dụ *"Điều 17. Hệ thống giám sát..."*), bản thân đoạn chữ đó không chứa số hiệu văn bản (`50/2024/TT-NHNN`). Vì Baseline không lưu metadata, cả bộ truy hồi lẫn LLM đều không biết Điều 17 này thuộc văn bản nào.

---

## Alternatives Considered

1. **Giữ nguyên Fixed-size Chunking nhưng giảm `chunk_size` xuống 800 ký tự (~170 từ):**
   * *Ưu điểm:* Không bị `vietnamese-sbert` cắt cụt.
   * *Nhược điểm:* Vẫn cắt ngang giữa câu/khoản và các chunk ở giữa văn bản vẫn mất số hiệu văn bản gốc.
2. **Chia đoạn phân cấp theo cấu trúc Pháp lý (`Chương -> Điều -> Khoản`) kèm Contextual Header Prefix (Được chọn):**
   * *Ưu điểm:* Tôn trọng ranh giới tự nhiên của quy phạm pháp luật; mọi chunk đều tự mang số hiệu và tiêu đề văn bản gốc.

---

## Decision

Chúng tôi thiết kế bộ chia đoạn theo cấu trúc văn bản pháp luật (`src/lawrag/chunking/legal_structure.py`) gồm 3 bước:
1. **Khôi phục dòng bị ngắt cứng (Line Unwrapping):** Nối các dòng bị ngắt giữa câu (`[a-zà-ỹ,;]\n` theo sau bởi chữ thường hoặc tên riêng viết hoa giữa câu như `Online Banking`), nhưng bảo toàn dấu xuống dòng trước các đề mục pháp lý (`Phần`, `Chương`, `Mục`, `Điều \d+`, `Căn cứ`, khoản đánh số `1.`, `2.`, số La Mã `I.`, điểm `a)`, `b)`). Giữ nguyên chữ hoa/thường để bảo toàn số hiệu văn bản và tên riêng.
2. **Tách theo đơn vị Điều / Khoản:**
   * Mỗi **Điều** là một đơn vị chunk chuẩn.
   * Nếu một Điều dài quá ngưỡng `max_words = 200` (`overlap_words = 25`, đảm bảo vừa khít cửa sổ 256 subword tokens của PhoBERT), tách tiếp theo từng **Khoản** bên trong Điều đó, đồng thời lặp lại câu dẫn đầu (`Điều X. ...`) cho các chunk con của Điều đó (không lặp dòng đầu với `Phần mở đầu` hay văn bản không có Điều).
   * Với 26,66% văn bản hành chính không chia theo "Điều" (như Thông báo, Công văn, Kế hoạch), chia theo các mục số La Mã (`I.`, `II.`) hoặc đoạn văn theo ngưỡng độ dài.
3. **Gắn Contextual Prefix vào đầu mỗi chunk:**
   Mỗi chunk đều được gắn dòng tiêu đề chuẩn hoá ở đầu nội dung và trong metadata (kèm `(năm <year>)` khi số hiệu khuyết năm ban hành như `595/QĐ-BHXH`):
   `[Văn bản: <doc_id> | <Tên/Trích yếu văn bản> | <Chương/Điều>]`

---

## Consequences

### Positive
* **Không còn mất mát do Truncation:** Độ dài mỗi chunk vừa khít cửa sổ token của Bi-Encoder (256–512 tokens).
* **Tăng độ chính xác cho cả Sparse, Dense và Generation:** Vì dòng `[Văn bản: 14/2022/TT-NHNN | ... | Điều 5]` nằm ngay trong văn bản của mọi chunk con, khi câu hỏi nhắc tới số hiệu hoặc tên văn bản thì mọi Điều của văn bản đó đều được khớp, và LLM luôn có sẵn số hiệu chính xác để viết câu mở đầu *"Căn cứ theo Điều X Thông tư Y..."*.

### Negative / Trade-offs
* Số lượng chunks có thể thay đổi so với 176.506 chunks của Baseline, đòi hỏi phải tạo index riêng cho nhóm thí nghiệm từ E1 trở đi.
