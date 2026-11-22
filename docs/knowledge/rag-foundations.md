# Cẩm nang Lý thuyết Nền tảng RAG (RAG Foundations for Learning & Research)

Tài liệu này giải thích bản chất toán học, trực giác (intuition) và ví dụ thực tế trong miền pháp luật Việt Nam của các khái niệm cốt lõi được sử dụng trong dự án `law-chatbot`: **RAG, Sparse Index (BM25 + tách từ tiếng Việt), Dense Index (Bi-Encoder + FAISS), Hybrid Fusion (RRF), và Cross-Encoder Reranker**.

> Để xem các quyết định áp dụng cụ thể các lý thuyết này vào mã nguồn dự án, hãy xem thư mục [**`docs/adr/`**](../adr/README.md).

---

## 1. Tại sao LLM cần RAG trong bài toán Pháp luật?

Một mô hình ngôn ngữ lớn (LLM) như `Qwen2.5-3B-Instruct` tuy viết tiếng Việt trôi chảy nhưng có 3 hạn chế cố hữu khi hỏi đáp pháp luật:
1. **Ảo giác (Hallucination):** Tự bịa ra số Điều, số Khoản hoặc mức phạt không có thật.
2. **Giới hạn thời gian (Knowledge Cutoff):** Không thể biết nội dung chi tiết của hàng chục nghìn Thông tư, Nghị định chuyên ngành hoặc văn bản mới ban hành.
3. **Thiếu căn cứ trích dẫn (Lack of Grounding):** Không thể trích dẫn chính xác từng câu chữ theo yêu cầu *"Căn cứ tại khoản X Điều Y Thông tư Z..."* nếu không có văn bản gốc trong ngữ cảnh.

**RAG (Retrieval-Augmented Generation)** biến bài toán *"Thi học thuộc lòng (Closed-book exam)"* thành bài toán *"Thi mở sách (Open-book exam)"*:
- **Tầng 1 — Retrieval (Truy hồi):** Từ kho 16.439 văn bản (~170.000 đoạn văn nhỏ gọi là **chunks**), tìm ra $k=5$ đoạn liên quan nhất đến câu hỏi $q$.
- **Tầng 2 — Generation (Sinh câu trả lời):** Ghép $k$ đoạn văn đó cùng câu hỏi $q$ vào **Prompt** để LLM đọc và tổng hợp câu trả lời.

---

## 2. Sparse Index vs. Dense Index — Hai trường phái tìm kiếm bổ trợ nhau

Máy tính không "đọc" chữ trực tiếp mà biến văn bản thành **vector số học**. Có hai trường phái biểu diễn vector: **Sparse (Thưa)** và **Dense (Đặc)**.

### 2.1. Sparse Index (Chỉ mục thưa — Tìm kiếm theo từ khoá / Lexical Search)

#### Trực giác & Cấu trúc Inverted Index
Giả sử từ điển tiếng Việt có $V = 50.000$ từ vựng khác nhau.
- Mỗi đoạn văn bản được biểu diễn bằng một vector dài **50.000 chiều**, mỗi chiều ứng với 1 từ trong từ điển (chiều #1 là `"ngân_hàng"`, chiều #2 là `"lãi_suất"`, ..., chiều #12.000 là `"50/2024/tt-nhnn"`).
- Vì một đoạn văn dài 300 từ chỉ chứa khoảng 100 từ khác nhau, nên trong 50.000 chiều đó có tới **49.900 chiều bằng `0`** (99,8% là số 0 $\rightarrow$ gọi là **Sparse Vector**).
- Để không tốn bộ nhớ lưu số 0, Sparse Index dùng cấu trúc **Chỉ mục đảo (Inverted Index)** giống mục lục cuối sách: lưu danh sách `Từ khoá -> [Các chunk_id chứa từ đó]`. Khi truy vấn chứa từ `"6150/tb-blđtbxh"`, máy tính chỉ cần tra bảng băm trong **< 1 mili-giây** là lấy ra ngay các chunk chứa số hiệu đó.

#### Giải thuật BM25 (Best Matching 25)
Với câu hỏi $Q = \{q_1, q_2, \dots, q_m\}$ và đoạn văn $D$, điểm BM25 được tính bằng:

$$\text{BM25}(Q, D) = \sum_{i=1}^{m} \text{IDF}(q_i) \cdot \frac{f(q_i, D) \cdot (k_1 + 1)}{f(q_i, D) + k_1 \cdot \left(1 - b + b \cdot \frac{|D|}{\text{avgdl}}\right)}$$

Ba thành phần cốt lõi của BM25:
1. **$\text{IDF}(q_i)$ (Inverse Document Frequency — Độ hiếm của từ):** Từ xuất hiện ở mọi văn bản (`"quy_định"`, `"theo"`) có $\text{IDF} \approx 0$. Từ cực hiếm như số hiệu `"14/2022/tt-nhnn"` hay thuật ngữ `"soft_otp"` có **$\text{IDF}$ rất cao**, giúp đoạn văn chứa từ hiếm này được cộng điểm đột biến.
2. **$f(q_i, D)$ và tham số bão hoà $k_1 \approx 1.5$ (Term Frequency Saturation):** Từ xuất hiện nhiều lần trong đoạn văn thì điểm tăng nhưng tiến dần tới ngưỡng bão hoà $k_1 + 1$ (tránh việc một đoạn lặp đi lặp lại 1 từ khoá phổ biến lấn át các từ khoá khác).
3. **$|D| / \text{avgdl}$ và tham số chuẩn hoá độ dài $b \approx 0.75$ (Length Normalization):** Chia cho tỉ lệ độ dài của đoạn văn $D$ so với độ dài trung bình $\text{avgdl}$ của toàn kho, giúp đoạn văn dài không chiếm ưu thế bất công so với đoạn văn ngắn súc tích.

> **Tại sao tiếng Việt cần tách từ ghép (`pyvi`) trước khi chạy BM25?**
> Khoảng trắng trong tiếng Việt tách **âm tiết (syllable)** chứ không tách **từ (word)**. Nếu tách theo khoảng trắng, *"Ngân hàng Nhà nước"* bị xé thành 4 âm tiết rời `"Ngân"`, `"hàng"`, `"Nhà"`, `"nước"` (vừa mất nghĩa, vừa có IDF thấp vì âm tiết `"nhà"`, `"nước"`, `"hàng"` xuất hiện ở khắp nơi). Dùng `pyvi` nối thành `"Ngân_hàng Nhà_nước"` giúp BM25 khớp chính xác khái niệm pháp lý.

---

### 2.2. Dense Index (Chỉ mục đặc — Tìm kiếm theo ngữ nghĩa / Semantic Search)

#### Trực giác & Mô hình Bi-Encoder
Điểm mù của BM25 là **khác từ nhưng cùng nghĩa (Lexical Gap)**:
- Câu hỏi: *"Bấm sai mật khẩu ứng dụng ngân hàng nhiều lần bị khoá thì làm sao mở?"*
- Văn bản luật: *"Trường hợp truy cập sai liên tiếp quá số lần quy định, phần mềm phải tự động khóa..."*

**Dense Retrieval** dùng mạng học sâu Transformer (**Bi-Encoder** như `vietnamese-sbert`, `vietnamese-bi-encoder`, `bge-m3`) để ánh xạ cả đoạn văn vào một không gian ngữ nghĩa liên tục gồm **$d = 768$ chiều số thực khác 0** (gọi là **Dense Vector**). Trong không gian này, hai câu cùng ý nghĩa (dù khác từ vựng) sẽ có vector nằm gần nhau ($\text{Cosine Similarity}$ cao hoặc khoảng cách Euclid $L_2$ nhỏ).

#### Giải thuật & Thư viện FAISS (Facebook AI Similarity Search)
Khi có $N = 176.506$ đoạn văn, mỗi đoạn là 1 vector $\mathbf{v}_i \in \mathbb{R}^{768}$, làm sao tìm nhanh Top-$k$ vector gần vector câu hỏi $\mathbf{v}_q \in \mathbb{R}^{768}$ nhất?
- **`faiss.IndexFlatL2` / `faiss.IndexFlatIP` (Exact KNN Search):** Lưu toàn bộ ma trận $N \times d$ liên tiếp trong RAM và dùng tập lệnh vector hoá phần cứng (SIMD AVX/NEON hoặc GPU CUDA) để nhân ma trận $\mathbf{v}_q \cdot \mathbf{V}^T$. Ở quy mô ~176k vectors (~540 MB), `IndexFlat` tìm ra kết quả **chính xác 100%** chỉ trong **1–2 mili-giây**.
- **`IndexIVF` / `IndexHNSW` (Approximate Nearest Neighbors):** Chỉ cần dùng khi quy mô lên tới hàng triệu – hàng tỷ vectors.

---

### 2.3. Tại sao kết hợp cả hai bằng Reciprocal Rank Fusion (RRF)?

| Loại câu hỏi pháp luật | Sparse (BM25) | Dense (FAISS) | Hybrid (BM25 + FAISS) |
|---|---|---|---|
| Nêu đích danh số hiệu (`50/2024/TT-NHNN`, `Điều 17`) | **Rất mạnh** (nhờ IDF cao) | **Yếu** (vector 768 chiều làm nhoè con số) | **Chính xác cao** |
| Chứa thuật ngữ/tên riêng (`Soft OTP`, `Vietcombank`) | **Rất mạnh** | **Trung bình** | **Chính xác cao** |
| Hỏi tình huống bằng lời văn đời thường (khác từ trong luật) | **Yếu** (không trùng từ) | **Rất mạnh** (hiểu đồng nghĩa) | **Chính xác cao** |

Vì điểm BM25 $\in [0, 50+]$ và điểm Cosine/L2 của FAISS không cùng đơn vị đo, ta hợp nhất hai bảng xếp hạng bằng công thức **Reciprocal Rank Fusion (RRF)** dựa trên **vị trí xếp hạng (rank)** của từng đoạn văn $c$:

$$\text{RRF\_Score}(c) = w_{\text{dense}} \cdot \frac{1}{60 + \text{rank}_{\text{FAISS}}(c)} + w_{\text{bm25}} \cdot \frac{1}{60 + \text{rank}_{\text{BM25}}(c)}$$

---

## 3. Bi-Encoder vs. Cross-Encoder Reranker (Kiến trúc Truy hồi 2 Tầng)

Tại sao sau khi Hybrid RRF lấy ra **Top-50 ứng viên**, ta lại dùng thêm **Cross-Encoder Reranker** để chọn **Top-5**?

```text
(a) Tầng 1 — Bi-Encoder (FAISS): Nhanh, quét toàn bộ 176.506 chunks
    Câu hỏi Q  ──> [Transformer] ──> Vector v_Q ─┐
                                                 ├──> So sánh góc giữa 2 vector nén sẵn
    Đoạn văn D ──> [Transformer] ──> Vector v_D ─┘    (Q và D được mã hoá ĐỘC LẬP, không nhìn thấy nhau!)

(b) Tầng 2 — Cross-Encoder (Reranker): Chính xác cao, chỉ chấm kỹ Top-50 ứng viên
    [CLS] Câu hỏi Q [SEP] Đoạn văn D [SEP] ──> [12 tầng Self-Attention chéo] ──> Điểm liên quan s ∈ [0, 1]
    (Mọi từ trong Q chú ý trực tiếp tới mọi từ trong D ngay từ tầng đầu tiên!)
```

- **Bi-Encoder** phải nén cả đoạn văn 300 từ thành 1 vector 768 số thực *trước khi biết người dùng sẽ hỏi gì*, nên bắt buộc phải hy sinh chi tiết nhỏ để đổi lấy tốc độ quét 176.506 chunks trong 2 mili-giây.
- **Cross-Encoder** không nén trước mà đưa đồng thời cả câu hỏi lẫn đoạn văn vào mạng Transformer để đối chiếu từng từ (token-by-token cross-attention). Chạy Cross-Encoder trên 176.506 chunks là bất khả thi (mất hàng chục phút mỗi câu hỏi), nhưng chạy trên **Top-50 ứng viên** do Hybrid RRF lọc ra thì chỉ mất **~0,15 giây trên GPU** mà đem lại độ chính xác vượt trội cho Top-5 đoạn cuối cùng đưa vào LLM.
