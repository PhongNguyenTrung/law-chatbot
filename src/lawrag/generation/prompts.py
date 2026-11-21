"""Prompt templates for Baseline reproduction (E0) and improved legal QA (E6-E9)."""

from __future__ import annotations

from lawrag.chunking.fixed_size import Chunk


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


def format_legal_prompt(question: str, chunks: list[Chunk], include_citation_labels: bool = True) -> list[dict[str, str]]:
    """Chat messages formatted in the exact legal citation style of RES answers."""
    ctx_blocks = []
    for i, c in enumerate(chunks, start=1):
        if include_citation_labels and c.doc_id:
            header = f"[Tài liệu {i} | Số hiệu: {c.doc_id}" + (f" | {c.section}]" if c.section else "]")
            ctx_blocks.append(f"{header}\n{c.text}")
        else:
            ctx_blocks.append(c.text)
    context = "\n\n".join(ctx_blocks)

    system_msg = (
        "Bạn là chuyên gia tư vấn pháp luật Việt Nam. Khi trả lời câu hỏi, hãy tuân thủ nghiêm ngặt văn phong chuẩn sau:\n"
        "1. Mở đầu câu trả lời bằng cụm từ: 'Căn cứ theo [Khoản ... Điều ... Tên/Số hiệu văn bản] quy định về ... như sau:'\n"
        "2. Trích dẫn đầy đủ, chi tiết các ý, khoản, điểm có liên quan dưới dạng gạch đầu dòng (- và +), giữ nguyên thuật ngữ pháp lý trong ngữ cảnh.\n"
        "3. Nếu ngữ cảnh không chứa văn bản trực tiếp, hãy dựa vào quy định pháp luật liên quan gần nhất và vẫn trình bày đầy đủ theo cấu trúc 'Căn cứ theo Điều ... quy định như sau:'."
    )
    user_msg = f"Ngữ cảnh tham khảo:\n{context}\n\nCâu hỏi: {question}\n\nHãy trả lời đầy đủ, chi tiết theo đúng văn phong pháp lý:"
    return [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ]
