"""Context selection, deduplication, source labeling, and lost-in-the-middle ordering (E9).

Implements the Context Integration component highlighted in Section 2 of the assignment:
1. Strips redundant inline `[Văn bản: ...]` prefixes before wrapping chunks in clean numbered
   citation headers so headers are never duplicated.
2. Removes near-duplicate sliding-window chunks from the same document (`Jaccard >= 0.85`).
3. Reorders passages using primacy/recency (`[rank1, rank3, ..., rank4, rank2]`, Liu et al., 2024)
   so the #1 passage is at the very start and the #2 passage sits immediately before the question.

System-boundary safe: uses ONLY `Chunk` metadata and generic string processing.
"""

from __future__ import annotations

import re
import unicodedata

from lawrag.chunking.fixed_size import Chunk

_INLINE_PREFIX_RE = re.compile(r"^\[Văn bản:\s*([^\n]+)\](?:[ \t]*\n|$)", re.UNICODE)
_WORD_RE = re.compile(r"\w+", re.UNICODE)


def strip_inline_chunk_prefix(text: str) -> tuple[str | None, str]:
    """Split a leading `[Văn bản: <meta>]` line (if present) from `text`, returning `(meta, body)`."""
    s = str(text).strip()
    m = _INLINE_PREFIX_RE.match(s)
    if not m:
        return None, s
    header_meta = m.group(1).strip()
    body = s[m.end() :].strip()
    return header_meta, body if body else s


def _word_set(text: str) -> set[str]:
    _, body = strip_inline_chunk_prefix(text)
    return set(_WORD_RE.findall(unicodedata.normalize("NFC", body).lower()))


def deduplicate_chunks(chunks: list[Chunk], jaccard_threshold: float = 0.85) -> list[Chunk]:
    """Drop near-duplicate chunks from the same source file while preserving rank order."""
    if len(chunks) <= 1 or jaccard_threshold >= 1.0:
        return list(chunks)

    kept: list[Chunk] = []
    kept_words: list[tuple[str, str, set[str]]] = []

    for c in chunks:
        ws = _word_set(c.text)
        is_dup = False
        if ws:
            for prev_doc, prev_file, prev_ws in kept_words:
                if prev_doc == c.doc_id and prev_file == c.filename and prev_ws:
                    inter = len(ws & prev_ws)
                    union = len(ws | prev_ws)
                    if union > 0 and (inter / union) >= jaccard_threshold:
                        is_dup = True
                        break
        if not is_dup:
            kept.append(c)
            kept_words.append((c.doc_id, c.filename, ws))
    return kept


def reorder_lost_in_the_middle(chunks: list[Chunk]) -> list[Chunk]:
    """Place highest-ranked chunks at the edges of the context window (`[0, 2, 4, ..., 3, 1]`).

    Rank #1 (`chunks[0]`) stays first (primacy) and Rank #2 (`chunks[1]`) moves to the end
    (recency, last in the context block), mitigating middle-context attention decay.
    """
    if len(chunks) <= 2:
        return list(chunks)
    evens = [chunks[i] for i in range(0, len(chunks), 2)]
    odds = [chunks[i] for i in range(1, len(chunks), 2)]
    return evens + list(reversed(odds))


def prepare_context_chunks(
    chunks: list[Chunk],
    context_mode: str = "raw",
    dedup_threshold: float = 0.85,
) -> list[Chunk]:
    """Select and order retrieved chunks according to `context_mode` (`'raw'` or `'structured_reordered'`)."""
    if context_mode == "raw":
        return list(chunks)
    if context_mode == "structured_reordered":
        deduped = deduplicate_chunks(chunks, jaccard_threshold=dedup_threshold)
        return reorder_lost_in_the_middle(deduped)
    raise ValueError(f"Unknown context_mode {context_mode!r}; expected 'raw' or 'structured_reordered'.")


def format_legal_context(chunks: list[Chunk], context_mode: str = "raw") -> str:
    """Format retrieved `chunks` into a prompt context string without duplicating bracketed headers."""
    if not chunks:
        return "(Không có tài liệu tham khảo)"

    blocks: list[str] = []
    if context_mode == "raw":
        for i, c in enumerate(chunks, start=1):
            inline_meta, _ = strip_inline_chunk_prefix(c.text)
            if inline_meta is not None:
                # `c.text` already begins with `[Văn bản: ...]` from `legal_structure`
                blocks.append(c.text.strip())
            elif c.doc_id:
                sec = f" | {c.section}" if c.section else ""
                blocks.append(f"[Tài liệu {i} | Số hiệu: {c.doc_id}{sec}]\n{c.text.strip()}")
            else:
                blocks.append(c.text.strip())
        return "\n\n".join(blocks)

    if context_mode == "structured_reordered":
        for i, c in enumerate(chunks, start=1):
            inline_meta, clean_body = strip_inline_chunk_prefix(c.text)
            if inline_meta:
                meta_str = f"Văn bản: {inline_meta}"
            elif c.doc_id:
                yr = f" (năm {c.year})" if (c.year and str(c.year) not in c.doc_id) else ""
                sec = f" | {c.section}" if c.section else ""
                meta_str = f"Văn bản: {c.doc_id}{yr}{sec}"
            else:
                meta_str = "Trích đoạn pháp luật"
            blocks.append(f"=== Tài liệu tham khảo {i} [{meta_str}] ===\n{clean_body}")
        return "\n\n".join(blocks)

    raise ValueError(f"Unknown context_mode {context_mode!r}")
