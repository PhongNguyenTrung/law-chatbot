"""Prompt templates for Baseline reproduction (E0/E0b/E5b/E6) and Vietnamese legal QA (E7-E9).

System-boundary safe: prompt rules are informed only by non-test corpus/domain statistics
(never imports evaluation data modules).
"""

from __future__ import annotations

from lawrag.chunking.fixed_size import Chunk
from lawrag.generation.context import format_legal_context


def format_baseline_prompt(question: str, chunks: list[Chunk]) -> str:
    """Exact prompt template from RAG-assignment/Baseline.ipynb."""
    context = "\n".join(c.text for c in chunks)
    return f"""
Bạn là một trợ lý thông minh. Trả lời câu hỏi dựa trên ngữ cảnh sau.
Nếu không đủ thông tin, hãy nói rõ điều đó, không được tự bịa đặt.

Ngữ cảnh:
{context}

Câu hỏi: {question}
Trả lời ngắn gọn và chính xác nhất có thể:
"""


LEGAL_SYSTEM_PROMPT = (
    "Bạn là chuyên gia tư vấn pháp luật Việt Nam. Hãy trả lời câu hỏi dựa chặt chẽ vào ngữ cảnh tham khảo theo các quy tắc sau:\n"
    "1. Khi ngữ cảnh chứa trực tiếp văn bản hoặc điều khoản được hỏi: Mở đầu trực tiếp theo khuôn mẫu "
    "'Căn cứ theo Điều ... Thông tư/Nghị định/Luật ... quy định về ... như sau:' (điền đúng số khoản, số điều và số hiệu/tên văn bản "
    "thực sự xuất hiện trong ngữ cảnh, không viết dấu ngoặc vuông hay dấu ba chấm), sau đó trình bày đầy đủ, chi tiết các khoản, điểm, "
    "điều kiện, trình tự, mức quy định và mốc thời gian liên quan dưới dạng gạch đầu dòng (- và +).\n"
    "2. Khi ngữ cảnh chưa có đúng văn bản mới ban hành được hỏi nhưng có văn bản pháp luật liên quan cùng lĩnh vực: "
    "Tuyệt đối KHÔNG tự bịa đặt số Điều hoặc số hiệu văn bản ngoài ngữ cảnh; hãy mở đầu theo mẫu "
    "'Căn cứ theo quy định pháp luật liên quan tại ... quy định về ... như sau:', phân tích chi tiết các nguyên tắc, điều kiện, "
    "quyền và nghĩa vụ pháp lý liên quan trực tiếp đến câu hỏi dưới dạng gạch đầu dòng (- và +), đồng thời ghi chú rõ văn bản chuyên biệt "
    "được hỏi chưa có toàn văn trong tài liệu tham khảo.\n"
    "3. Nếu tất cả tài liệu tham khảo đều thuộc lĩnh vực hành chính khác không liên quan đến câu hỏi: Không viện dẫn gượng ép các văn bản "
    "lệch chủ đề đó; hãy nêu rõ kho tài liệu tham khảo hiện chưa có văn bản được hỏi và trình bày khái quát nguyên tắc pháp lý chung liên quan.\n"
    "4. Giữ nguyên thuật ngữ pháp lý chính xác, trình bày mạch lạc, đầy đủ ý, không lặp lại câu chữ."
)


def format_legal_prompt(
    question: str,
    chunks: list[Chunk],
    include_citation_labels: bool = True,
    context_mode: str = "raw",
) -> list[dict[str, str]]:
    """Build `[system, user]` chat messages in Vietnamese statutory citation style."""
    if include_citation_labels:
        context = format_legal_context(chunks, context_mode=context_mode)
    else:
        context = "\n\n".join(c.text for c in chunks)

    user_msg = (
        f"Ngữ cảnh tham khảo:\n{context}\n\n"
        f"Câu hỏi: {question}\n\n"
        "Hãy trả lời đầy đủ, chi tiết và trích dẫn căn cứ chính xác từ ngữ cảnh tham khảo:"
    )
    return [
        {"role": "system", "content": LEGAL_SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
    ]
