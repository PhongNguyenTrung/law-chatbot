"""Corpus metadata parsing & RES legal citation mapping.

Handles three key quirks discovered during Phase 1 EDA:
1. macOS APFS stores filenames in Unicode NFD (`QĐ` -> `Q` + combining stroke);
   all document IDs and filenames are normalized to NFC.
2. Filenames in `export_1/` encode the official document number (`Số hiệu VBPL`)
   with `/` replaced by `_` and optional duplicate suffixes `_1`, `_2`, ...
3. Laws passed by the National Assembly (`Luật` / `Bộ luật`) are cited by name
   + year in RES answers (e.g. `Bộ luật Lao động 2019`), whereas their corpus
   filenames use the National Assembly law number (e.g. `45_2019_QH14.txt`).
4. A document number is not a unique key: numbers without a year (`145/QĐ-TTg`) are reused
   every year and `-UBND`/`-HĐND` numbers by every province. `match_citation` checks the issue
   year / province from the file header before counting a citation as present in the corpus.
"""

from __future__ import annotations

import os
import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

# National Assembly laws present in export_1/ mapped from their canonical Vietnamese
# title (lowercase NFC) to their official document number in the corpus.
NAMED_LAW_ALIASES: dict[str, str] = {
    "bộ luật lao động 2019": "45/2019/QH14",
    "bộ luật lao động năm 2019": "45/2019/QH14",
    "luật bảo hiểm xã hội 2024": "41/2024/QH15",
    "luật bảo hiểm xã hội năm 2024": "41/2024/QH15",
    "luật bảo hiểm xã hội 2014": "58/2014/QH13",
    "luật bảo hiểm xã hội năm 2014": "58/2014/QH13",
    "luật công đoàn 2024": "50/2024/QH15",
    "luật công đoàn năm 2024": "50/2024/QH15",
    "luật công đoàn 2012": "12/2012/QH13",
    "luật việc làm 2013": "38/2013/QH13",
    "luật giáo dục 2015": "07/VBHN-VPQH",
    "luật an toàn, vệ sinh lao động": "14/VBHN-VPQH",
}

VI_UPPER = "A-ZĐÀÁẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬÈÉẺẼẸÊẾỀỂỄỆÌÍỈĨỊÒÓỎÕỌÔỐỒỔỖỘƠỚỜỞỠỢÙÚỦŨỤƯỨỪỬỮỰỲÝỶỸỴ"
VI_LOWER = "a-zđàáảãạăắằẳẵặâấầẩẫậèéẻẽẹêếềểễệìíỉĩịòóỏõọôốồổỗộơớờởỡợùúủũụưứừửữựỳýỷỹỵ"

# Issuer segment of a document number: uppercase letters/digits starting with a letter
# ("NĐ", "CP", "BLĐTBXH", "QH15"), plus the Prime Minister's "TTg" (only lowercase allowed).
_ID_SEGMENT = r"(?:[A-ZĐ][A-ZĐ0-9]*TTg|TTg|[A-ZĐ][A-ZĐ0-9]*)"
# The ID must end at a real boundary: not inside a word, not before "-<word>", but a glued
# capitalised word is accepted ("TT-NHNNBổ sung" -> "TT-NHNN").
_ID_END = rf"(?=$|[^\w-]|-(?!\w)|[{VI_UPPER}][{VI_LOWER}])"
DOC_NUMBER_RE = re.compile(
    r"(?i:Thông tư(?: liên tịch)?|Nghị định|Quyết định|Thông báo|Nghị quyết|Chỉ thị|Công điện|Văn bản hợp nhất|Hướng dẫn)"
    r"\s*(?i:số\s*)?"
    rf"(\d{{1,5}}(?:/\d{{4}})?/{_ID_SEGMENT}(?:-{_ID_SEGMENT})*){_ID_END}"
)

NAMED_LAW_RE = re.compile(
    r"((?:Bộ luật|Luật)\s+[A-ZĐÁÀẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬÉÈẺẼẸÊẾỀỂỄỆÍÌỈĨỊÓÒỎÕỌÔỐỒỔỖỘƠỚỜỞỠỢÚÙỦŨỤƯỨỪỬỮỰÝỲỶỸỴ]"
    r"[^\n,;.;:()]{3,45}?\s+(?:năm\s+)?\d{4})"
)


def normalize_doc_id(raw: str) -> str:
    """Return canonical uppercase NFC document ID (resolving known named-law aliases)."""
    s = unicodedata.normalize("NFC", str(raw)).strip()
    s = re.sub(r"\s+", " ", s)
    low = s.lower()
    if low in NAMED_LAW_ALIASES:
        return NAMED_LAW_ALIASES[low]
    return s.upper()


def filename_to_doc_id(filename: str) -> str:
    """Convert an `export_1/` filename like `14_2022_TT-NHNN_1.txt` -> `14/2022/TT-NHNN`."""
    s = unicodedata.normalize("NFC", Path(filename).name)
    stem = re.sub(r"\.txt$", "", s, flags=re.IGNORECASE).lstrip("_")
    base = re.sub(r"_[0-9]{1,2}$", "", stem)
    return base.replace("_", "/").upper()


def drop_truncated_ids(ids: list[str]) -> list[str]:
    """Remove IDs that are a strict prefix of another ID in the list (`50/2024/TT` vs `50/2024/TT-NHNN`)."""
    return [i for i in ids if not any(j != i and j.startswith(i) for j in ids)]


def repair_truncated_ids(ids: list[str], candidates: list[str]) -> list[str]:
    """Replace each truncated ID (e.g. `11/2023/QĐ-TT`) by its unique full form among `candidates`."""
    out = []
    for i in ids:
        longer = [c for c in candidates if c != i and c.startswith(i)]
        out.append(longer[0] if len(longer) == 1 else i)
    return list(dict.fromkeys(out))


def extract_citations_from_text(text: str) -> list[str]:
    """Extract canonical document IDs or named laws from a Vietnamese legal answer/question."""
    s = unicodedata.normalize("NFC", str(text))
    found: list[str] = []
    for m in DOC_NUMBER_RE.findall(s):
        cid = normalize_doc_id(m)
        if cid not in found:
            found.append(cid)
    for m in NAMED_LAW_RE.findall(s):
        cid = normalize_doc_id(m)
        if cid not in found:
            found.append(cid)
    return found


HEADER_CHARS = 1500
HEADER_NUMBER_RE = re.compile(r"Số\s*[:：]\s*([0-9][^\s,;]*/[^\s,;]+)")
HEADER_DATE_YEAR_RE = re.compile(r"ngày\s+\d{1,2}\s+tháng\s+\d{1,2}\s+năm\s+((?:19|20)\d\d)", re.IGNORECASE)
HEADER_PLACE_RE = re.compile(r"(?:TỈNH|THÀNH PHỐ)\s+([^\n\-–—*]+?)\s*(?:\n|-{2,}|\*|CỘNG HÒA|CỘNG HOÀ)")
YEAR_IN_ID_RE = re.compile(r"/((?:19|20)\d\d)/")
ALIAS_DOC_IDS = frozenset(NAMED_LAW_ALIASES.values())
# Issuers whose document numbers are reused by every province (no province code in the ID).
LOCAL_ISSUER_RE = re.compile(r"-(?:UBND|HĐND)\b|/(?:UBND|HĐND)\b")


@dataclass(frozen=True)
class CorpusDoc:
    """Metadata of one corpus file, read from its filename and first lines (header)."""

    filename: str  # NFC filename
    doc_id: str  # canonical ID derived from the filename
    header_id: str | None  # canonical ID from the "Số:" header field, if any
    year: int | None  # issue year from the header date "ngày .. tháng .. năm YYYY"
    place: str | None  # issuing province/city for local bodies (e.g. "BẮC NINH")


def read_corpus_doc(path: str | Path) -> CorpusDoc:
    path = Path(path)
    nfc_name = unicodedata.normalize("NFC", path.name)
    with open(path, encoding="utf-8", errors="ignore") as fh:
        header = unicodedata.normalize("NFC", fh.read(HEADER_CHARS))
    m_num = HEADER_NUMBER_RE.search(header)
    m_year = HEADER_DATE_YEAR_RE.search(header)
    # Issuer block is the text before the national motto ("CỘNG HÒA XÃ HỘI CHỦ NGHĨA ...").
    issuer_block = re.split(r"CỘNG HÒA|CỘNG HOÀ|VIỆT NAM DÂN CHỦ", header, maxsplit=1)[0]
    m_place = HEADER_PLACE_RE.search(issuer_block + "\n")
    return CorpusDoc(
        filename=nfc_name,
        doc_id=filename_to_doc_id(nfc_name),
        header_id=normalize_doc_id(m_num.group(1).rstrip(".")) if m_num else None,
        year=int(m_year.group(1)) if m_year else None,
        place=re.sub(r"\s+", " ", m_place.group(1)).strip().upper() if m_place else None,
    )


@lru_cache(maxsize=4)
def _load_corpus_docs_cached(corpus_dir: str) -> tuple[CorpusDoc, ...]:
    cdir = Path(corpus_dir)
    return tuple(read_corpus_doc(cdir / f) for f in sorted(os.listdir(cdir)) if f.endswith(".txt"))


def load_corpus_docs(corpus_dir: str | Path) -> tuple[CorpusDoc, ...]:
    """Header metadata for every `.txt` file in `corpus_dir` (cached per directory)."""
    return _load_corpus_docs_cached(str(Path(corpus_dir).resolve()))


def build_corpus_docs_by_id(corpus_dir: str | Path) -> dict[str, list[CorpusDoc]]:
    """Map canonical doc_id -> corpus files, keyed by BOTH the filename ID and the header "Số:" ID."""
    index: dict[str, list[CorpusDoc]] = {}
    for doc in load_corpus_docs(corpus_dir):
        for key in dict.fromkeys(k for k in (doc.doc_id, doc.header_id) if k):
            index.setdefault(key, []).append(doc)
    return index


def build_corpus_doc_index(corpus_dir: str | Path) -> dict[str, list[str]]:
    """Map canonical doc_id -> list of NFC filenames (filename ID and header "Số:" ID).

    This is a raw number lookup; use `match_citation` to check that a cited document is the
    same document (same issue year / same province) and not just one sharing its number.
    """
    return {k: [d.filename for d in docs] for k, docs in build_corpus_docs_by_id(corpus_dir).items()}


def _mention_re(doc_id: str) -> re.Pattern:
    """Whole-ID mention: `45/QĐ-TTG` must not match inside `145/QĐ-TTg` or `45/QĐ-TTg-BNV`."""
    return re.compile(rf"(?<![\w/]){re.escape(doc_id)}(?!\w|-\w)", re.IGNORECASE)


def cited_years(doc_id: str, text: str) -> list[int]:
    """Years attached to each mention of `doc_id` in `text`.

    Recognised forms: `145/QĐ-TTg năm 2024`, `282/QĐ-TTg/2018`, `595/QĐ-BHXH ngày 14/4/2017`,
    `... ngày 14 tháng 4 năm 2017`. Returns an empty list when the ID is mentioned without a year
    (or not mentioned at all, e.g. when it came from a named-law alias).
    """
    s = unicodedata.normalize("NFC", str(text))
    years = []
    for m in _mention_re(doc_id).finditer(s):
        tail = s[m.end() : m.end() + 40]
        y = re.match(
            r"\s*(?:/|năm\s+|ngày\s+\d{1,2}(?:\s+tháng\s+|/)\d{1,2}(?:\s+năm\s+|/))((?:19|20)\d\d)\b",
            tail,
            flags=re.IGNORECASE,
        )
        if y:
            years.append(int(y.group(1)))
    return years


def match_citation(doc_id: str, qa_text: str, docs_by_id: dict[str, list[CorpusDoc]]) -> list[CorpusDoc]:
    """Corpus files that really are the document `doc_id` cited in `qa_text`.

    A document number alone is not unique:
    * IDs without a year (`145/QĐ-TTg`, `07/VBHN-VPQH`) are reused every year, so the year the
      QA text attaches to the citation must equal the issue year in the file header. If the QA
      text mentions the ID but never with a year, the match cannot be verified and is rejected.
      A year-less ID absent from the text is trusted only if it comes from NAMED_LAW_ALIASES.
    * Local-government IDs (`47/2024/QĐ-UBND`) are reused by every province, so the issuing
      province from the file header must also appear in the QA text.
    """
    candidates = docs_by_id.get(doc_id, [])
    if not candidates:
        return []
    if not YEAR_IN_ID_RE.search(doc_id):
        mentioned = _mention_re(doc_id).search(unicodedata.normalize("NFC", qa_text))
        if mentioned:  # cited by number in the text -> its year must agree with the file header
            years = set(cited_years(doc_id, qa_text))
            candidates = [d for d in candidates if d.year is not None and d.year in years]
        elif doc_id not in ALIAS_DOC_IDS:
            # Not written in the text (e.g. an Excel ID spelled differently) and not from the
            # curated NAMED_LAW_ALIASES table -> the year cannot be checked.
            return []
    if LOCAL_ISSUER_RE.search(doc_id):
        low = unicodedata.normalize("NFC", qa_text).lower()
        candidates = [d for d in candidates if d.place and d.place.lower() in low]
    return candidates
