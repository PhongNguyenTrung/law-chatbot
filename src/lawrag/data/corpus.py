"""Corpus metadata and document-number parsing. SAFE for system code (no RES knowledge).

Everything here is derived from the legal corpus `export_1/` or from the generic format of
Vietnamese document numbers. Label cleaning that was designed by reading RES answers (named-law
aliases, title variants, citation verification) lives in `lawrag.data.labels` (eval only).

Quirks handled:
1. macOS APFS stores filenames in Unicode NFD (`QĐ` -> `Q` + combining stroke); all document
   IDs and filenames are normalized to NFC.
2. Filenames in `export_1/` encode the document number (`Số hiệu VBPL`) with `/` replaced by
   `_` and optional duplicate suffixes `_1`, `_2`, ...
3. A document number glued to the next word ("TT-NHNNBước") is split using the issuer codes
   seen in the corpus (`issuer_codes.txt`).
"""

from __future__ import annotations

import os
import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

VI_UPPER = "A-ZĐÀÁẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬÈÉẺẼẸÊẾỀỂỄỆÌÍỈĨỊÒÓỎÕỌÔỐỒỔỖỘƠỚỜỞỠỢÙÚỦŨỤƯỨỪỬỮỰỲÝỶỸỴ"
VI_LOWER = "a-zđàáảãạăắằẳẵặâấầẩẫậèéẻẽẹêếềểễệìíỉĩịòóỏõọôốồổỗộơớờởỡợùúủũụưứừửữựỳýỷỹỵ"
_VI_VOWELS = "aàáảãạăằắẳẵặâầấẩẫậeèéẻẽẹêềếểễệiìíỉĩịoòóỏõọôồốổỗộơờớởỡợuùúủũụưừứửữựyỳýỷỹỵ"
# Start of a Vietnamese syllable: optional initial consonant (cluster) followed by a vowel.
_VI_SYLLABLE_START_RE = re.compile(rf"(?:ngh|ng|nh|ch|gh|gi|kh|ph|qu|th|tr|[bcdđghklmnpqrstvx])?[{_VI_VOWELS}]")

# Corpus-derived lists, committed so results do not depend on the corpus being present
# (regenerate with scripts/build_corpus_lists.py).
ISSUER_CODES_FILE = Path(__file__).with_name("issuer_codes.txt")
CORPUS_LAW_NUMBERS_FILE = Path(__file__).with_name("corpus_law_numbers.txt")


def _read_list(path: Path) -> frozenset[str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return frozenset(line.strip() for line in lines if line.strip() and not line.startswith("#"))


@lru_cache(maxsize=1)
def issuer_codes() -> frozenset[str]:
    """Issuer-code segments seen in corpus document numbers (uppercase)."""
    return _read_list(ISSUER_CODES_FILE)


@lru_cache(maxsize=1)
def corpus_law_numbers() -> frozenset[str]:
    """National Assembly law numbers ("45/2019/QH14") that have a file in the corpus."""
    return _read_list(CORPUS_LAW_NUMBERS_FILE)


# Issuer segment of a document number: an uppercase run starting with a letter ("NĐ", "CP",
# "BLĐTBXH", "QH15"), plus the Prime Minister's "TTg". The lookahead `(?![A-ZĐ0-9])` keeps the
# run from being cut short by backtracking (same effect as a possessive `*+`, which needs
# Python 3.11); a glued following word is split off in `split_glued_word`.
_ID_SEGMENT = r"[A-ZĐ][A-ZĐ0-9]*(?![A-ZĐ0-9])(?:(?<=TT)g)?"
DOC_NUMBER_RE = re.compile(
    r"(?i:Thông tư(?: liên tịch)?|Nghị định|Quyết định|Thông báo|Nghị quyết|Chỉ thị|Công điện|Văn bản hợp nhất|Hướng dẫn)"
    r"\s*(?i:số\s*)?"
    rf"(\d{{1,5}}(?:/\d{{4}})?/{_ID_SEGMENT}(?:-{_ID_SEGMENT})*)(?=([{VI_LOWER}]{{0,8}}))"
)
# National Assembly law numbers are unambiguous wherever they appear ("... số 47/2010/QH12").
LAW_NUMBER_RE = re.compile(r"(?<![\w/])(\d{1,5}/\d{4}/QH\d{1,2})(?![\w/])")

HEADER_CHARS = 1500
HEADER_NUMBER_RE = re.compile(r"Số\s*[:：]\s*([0-9][^\s,;]*/[^\s,;]+)")
HEADER_DATE_YEAR_RE = re.compile(r"ngày\s+\d{1,2}\s+tháng\s+\d{1,2}\s+năm\s+((?:19|20)\d\d)", re.IGNORECASE)
_PLACE_WORDS = rf"[{VI_UPPER}0-9]+(?:[ \t]+[{VI_UPPER}0-9]+)*"
_PLACE_END = r"(?=[ \t]*(?:\n|-{2,}|\*|$))"
# Province / city, allowing a hyphenated name ("BÀ RỊA - VŨNG TÀU") and a wrapped "THÀNH\nPHỐ".
HEADER_PROVINCE_RE = re.compile(rf"(?:TỈNH|THÀNH\s+PHỐ)\s+({_PLACE_WORDS}(?:[ \t]*[-–][ \t]*{_PLACE_WORDS})?){_PLACE_END}")
HEADER_DISTRICT_RE = re.compile(rf"((?:QUẬN|HUYỆN|THỊ\s+XÃ)\s+{_PLACE_WORDS}){_PLACE_END}")
_MOTTO_RE = re.compile(r"CỘNG\s+H(?:ÒA|OÀ)|VIỆT\s+NAM\s+DÂN\s+CHỦ")
YEAR_IN_ID_RE = re.compile(r"/((?:19|20)\d\d)/")
# Issuers whose document numbers are reused by every province (no province code in the ID).
LOCAL_ISSUER_RE = re.compile(r"-(?:UBND|HĐND)\b|/(?:UBND|HĐND)\b")


def normalize_number(raw: str) -> str:
    """Canonical form of a document number: NFC, single spaces, uppercase."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", str(raw))).strip().upper()


def filename_to_doc_id(filename: str) -> str:
    """Convert an `export_1/` filename like `14_2022_TT-NHNN_1.txt` -> `14/2022/TT-NHNN`."""
    s = unicodedata.normalize("NFC", Path(filename).name)
    stem = re.sub(r"\.txt$", "", s, flags=re.IGNORECASE).lstrip("_")
    base = re.sub(r"_[0-9]{1,2}$", "", stem)
    return base.replace("_", "/").upper()


def split_glued_word(raw_id: str, lower_tail: str) -> str:
    """Handle a document number glued to the next word, using corpus issuer codes.

    `TT-NHNNBước`: "NHNNB" is not an issuer code but "NHNN" is, and "Bước" starts a syllable
    -> `TT-NHNN`. `TT-NHNNhoặc`, `NĐ-CPhướng`: "NHNN"/"CP" are issuer codes -> kept whole.
    Unknown issuers are never cut.
    """
    seg = re.split(r"[/-]", raw_id)[-1].upper()
    if not lower_tail or len(seg) < 2 or not seg[-1].isalpha() or seg in issuer_codes():
        return raw_id
    if seg[:-1] in issuer_codes() and _VI_SYLLABLE_START_RE.match((seg[-1] + lower_tail).lower()):
        return raw_id[:-1]
    return raw_id


def extract_doc_numbers(text: str) -> list[str]:
    """Document numbers written in `text` (generic patterns only; no named-law knowledge)."""
    s = unicodedata.normalize("NFC", str(text))
    found = [normalize_number(split_glued_word(raw, tail)) for raw, tail in DOC_NUMBER_RE.findall(s)]
    found += [normalize_number(m) for m in LAW_NUMBER_RE.findall(s)]
    return list(dict.fromkeys(found))


@dataclass(frozen=True)
class CorpusDoc:
    """Metadata of one corpus file, read from its filename and first lines (header)."""

    filename: str  # NFC filename
    doc_id: str  # canonical ID derived from the filename
    header_id: str | None  # canonical ID from the "Số:" header field, if any
    year: int | None  # issue year from the header date "ngày .. tháng .. năm YYYY"
    place: str | None  # issuing province/city ("BẮC NINH") or district ("QUẬN 10") for local bodies


def read_corpus_doc(path: str | Path) -> CorpusDoc:
    path = Path(path)
    nfc_name = unicodedata.normalize("NFC", path.name)
    with open(path, encoding="utf-8", errors="ignore") as fh:
        header = unicodedata.normalize("NFC", fh.read(HEADER_CHARS))
    m_num = HEADER_NUMBER_RE.search(header)
    m_year = HEADER_DATE_YEAR_RE.search(header)
    # Issuer block is the text before the national motto ("CỘNG HÒA XÃ HỘI CHỦ NGHĨA ...").
    issuer_block = _MOTTO_RE.split(header, maxsplit=1)[0] + "\n"
    m_place = HEADER_PROVINCE_RE.search(issuer_block) or HEADER_DISTRICT_RE.search(issuer_block)
    place = None
    if m_place:
        place = re.sub(r"\s*[-–]\s*", " - ", re.sub(r"\s+", " ", m_place.group(1))).strip().upper()
    return CorpusDoc(
        filename=nfc_name,
        doc_id=filename_to_doc_id(nfc_name),
        header_id=normalize_number(m_num.group(1).rstrip(".")) if m_num else None,
        year=int(m_year.group(1)) if m_year else None,
        place=place,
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

    This is a raw number lookup; `lawrag.data.labels.match_citation` checks that a cited
    document is the same document (issue year / province) and not just one sharing its number.
    """
    return {k: [d.filename for d in docs] for k, docs in build_corpus_docs_by_id(corpus_dir).items()}
