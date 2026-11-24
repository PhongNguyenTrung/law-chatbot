"""RES citation-label cleaning and verification. EVALUATION ONLY.

The tables and rules in this module were designed by reading RES answers, so they encode
knowledge of the evaluation set. System code (chunking, index, retrieval, generation, app) must
NOT import this module (AGENTS.md rule 2, enforced by tests/test_system_boundary.py); it may
use the corpus-only helpers in `lawrag.data.corpus`.

Label problems handled:
1. Laws (`Luật` / `Bộ luật`) are cited by name + year ("Bộ luật Lao động 2019"), with several
   wordings for one law; the corpus names their files by law number (`45_2019_QH14.txt`).
2. The Excel column truncates some numbers (`11/2023/QĐ-TT`, `72/2025/QH`); they are repaired
   from the full form written in the question/answer.
3. A document number is not a unique key: numbers without a year (`145/QĐ-TTg`) are reused
   every year and `-UBND`/`-HĐND` numbers by every province. `match_citation` checks the issue
   year / province from the file header before counting a citation as present in the corpus.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter

from lawrag.data.corpus import (
    LOCAL_ISSUER_RE,
    VI_LOWER,
    VI_UPPER,
    YEAR_IN_ID_RE,
    CorpusDoc,
    corpus_law_numbers,
    extract_doc_numbers,
    normalize_number,
)

# National Assembly laws present in export_1/ mapped from their canonical title (lowercase NFC,
# see `canonical_law_title`: no "năm" before the year) to their document number in the corpus.
# Every target was checked against the title in the corpus file header.
NAMED_LAW_ALIASES: dict[str, str] = {
    "bộ luật lao động 2019": "45/2019/QH14",
    "luật bảo hiểm xã hội 2024": "41/2024/QH15",
    "luật bảo hiểm xã hội 2014": "58/2014/QH13",
    "luật công đoàn 2024": "50/2024/QH15",
    "luật công đoàn 2012": "12/2012/QH13",
    "luật việc làm 2013": "38/2013/QH13",
    "luật giáo dục 2015": "07/VBHN-VPQH",
    # 14/VBHN-VPQH is NOT used: that number is shared by two corpus files (Luật ATVSLĐ 2024
    # consolidation and Luật Người lao động đi làm việc ở nước ngoài 2023).
    "luật an toàn, vệ sinh lao động 2015": "84/2015/QH13",
    "luật an toàn, vệ sinh lao động": "84/2015/QH13",
}
ALIAS_TARGETS = frozenset(NAMED_LAW_ALIASES.values())

# Different wordings of the same law title -> one canonical wording (lowercase, prefix match).
LAW_TITLE_VARIANTS: dict[str, str] = {
    "luật tổ chức tín dụng": "luật các tổ chức tín dụng",
    "luật tổ chức các tín dụng": "luật các tổ chức tín dụng",
    "luật ngân hàng nhà nước": "luật ngân hàng nhà nước việt nam",
}

# One character of a law title. A comma is allowed only before a lowercase word that is not a
# citation unit ("Luật An toàn, vệ sinh lao động"), and the title never runs into
# "Điều/khoản/điểm" (that starts a new citation: "Luật Việc làm, khoản 2 Điều 3 Bộ luật ...").
_TITLE_CHAR = (
    r"(?:(?!\s(?:Điều|điều|Khoản|khoản|Điểm|điểm)\s)[^\n,;.:()]"
    rf"|,(?=\s*[{VI_LOWER}])(?!\s*(?:khoản|điểm|điều)\b))"
)
NAMED_LAW_RE = re.compile(rf"((?:Bộ luật|Luật)\s+[{VI_UPPER}]{_TITLE_CHAR}{{3,45}}?\s+(?:năm\s+)?\d{{4}})")
# "Luật Các tổ chức tín dụng số 47/2010/QH12": name and number of the same law.
LAW_NAME_NUMBER_RE = re.compile(
    rf"((?:Bộ luật|Luật)\s+[{VI_UPPER}]{_TITLE_CHAR}{{3,60}}?)(?:\s+(?:năm\s+)?\d{{4}})?\s+số\s+(\d{{1,5}}/(\d{{4}})/QH\d{{1,2}})"
)
_INNER_LAW_RE = re.compile(rf"\s(?:Bộ luật|Luật)\s+[{VI_UPPER}]")


def canonical_law_title(title: str) -> str:
    """Lowercase canonical wording of a law title: no "năm"/"mới nhất" before the year, variants folded."""
    low = re.sub(r"\s+", " ", unicodedata.normalize("NFC", title)).strip().lower()
    low = re.sub(r"\s+mới nhất(?=(?:\s+năm)?\s+(?:19|20)\d\d$)", "", low)
    low = re.sub(r"\s+năm\s+((?:19|20)\d\d)$", r" \1", low)
    for variant, canon in LAW_TITLE_VARIANTS.items():
        if low.startswith(variant + " ") and not low.startswith(canon):
            low = canon + low[len(variant) :]
    return low


def _is_law_title(s: str) -> bool:
    return s.lower().startswith(("luật ", "bộ luật "))


def resolve_alias(raw: str) -> str | None:
    """Corpus document number for a law title listed in NAMED_LAW_ALIASES, else None."""
    s = unicodedata.normalize("NFC", str(raw)).strip()
    return NAMED_LAW_ALIASES.get(canonical_law_title(s)) if _is_law_title(s) else None


def normalize_doc_id(raw: str) -> str:
    """Canonical label ID: alias target / canonical law title for laws, else the normalized number."""
    s = re.sub(r"\s+", " ", unicodedata.normalize("NFC", str(raw))).strip()
    if _is_law_title(s):
        return resolve_alias(s) or canonical_law_title(s).upper()
    return normalize_number(s)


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


def _law_title_id(title: str) -> tuple[str, bool]:
    """ID for a NAMED_LAW_RE match and whether it came from NAMED_LAW_ALIASES.

    When another law starts inside the match, the year belongs to that inner law:
    * a known inner law is used ("Luật Việc làm và Bộ luật Lao động 2019" -> 45/2019/QH14);
    * after " và ", the inner title is used ("Luật Việc làm và Luật Đất đai 2024" -> Luật Đất đai
      2024), except for amending laws, whose title names other laws ("Luật Cán bộ, công chức và
      Luật Viên chức sửa đổi 2019", "Luật Sửa đổi Bộ luật Hình sự 2017").
    """
    inner = list(_INNER_LAW_RE.finditer(title))
    for m in inner:
        alias = resolve_alias(title[m.start() + 1 :])
        if alias:
            return alias, True
    alias = resolve_alias(title)
    if alias:
        return alias, True
    if "sửa đổi" not in title.lower():
        for m in reversed(inner):
            if title[: m.start()].endswith(" và") or title[: m.start() + 1].endswith(" và "):
                return normalize_doc_id(title[m.start() + 1 :]), False
    return normalize_doc_id(title), False


def extract_citations_with_aliases(text: str) -> tuple[list[str], set[str]]:
    """Canonical IDs cited in `text`, plus the subset produced by NAMED_LAW_ALIASES resolution."""
    s = unicodedata.normalize("NFC", str(text))
    found = extract_doc_numbers(s)
    aliased: set[str] = set()
    for title in NAMED_LAW_RE.findall(s):
        cid, is_alias = _law_title_id(title)
        found.append(cid)
        if is_alias:
            aliased.add(cid)
    return list(dict.fromkeys(found)), aliased


def extract_citations_from_text(text: str) -> list[str]:
    """Extract canonical document IDs or named laws from a Vietnamese legal answer/question."""
    return extract_citations_with_aliases(text)[0]


def law_number_names(texts) -> dict[str, str]:
    """Law number -> canonical law title, from "Luật X số N/YYYY/QHxx" written in `texts`.

    Used to give one ID to a law cited by number in one place and by name elsewhere. Numbers of
    laws that have a file in the corpus keep their number, since coverage is looked up by number.
    """
    seen: dict[str, Counter] = {}
    for text in texts:
        for title, number, year in LAW_NAME_NUMBER_RE.findall(unicodedata.normalize("NFC", str(text))):
            number = normalize_number(number)
            name = _law_title_id(f"{title} {year}")[0]
            if number not in ALIAS_TARGETS and number not in corpus_law_numbers() and name != number:
                seen.setdefault(number, Counter())[name] += 1
    return {number: names.most_common(1)[0][0] for number, names in seen.items()}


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


def _norm_place(s: str) -> str:
    return re.sub(r"[\s\-–—]+", " ", unicodedata.normalize("NFC", s).lower()).strip()


def match_citation(
    doc_id: str, qa_text: str, docs_by_id: dict[str, list[CorpusDoc]], from_alias: bool = False
) -> list[CorpusDoc]:
    """Corpus files that really are the document `doc_id` cited in `qa_text`.

    A document number alone is not unique:
    * IDs without a year (`145/QĐ-TTg`, `07/VBHN-VPQH`) are reused every year, so the year the
      QA text attaches to the citation must equal the issue year in the file header. If the QA
      text mentions the ID but never with a year, the match cannot be verified and is rejected.
      A year-less ID absent from the text is trusted only when `from_alias` says it was produced
      by resolving a law title through NAMED_LAW_ALIASES (not merely equal to an alias value).
    * Local-government IDs (`47/2024/QĐ-UBND`) are reused by every province, so the issuing
      province (or district) from the file header must also appear in the QA text.
    """
    candidates = docs_by_id.get(doc_id, [])
    if not candidates:
        return []
    if not YEAR_IN_ID_RE.search(doc_id):
        mentioned = _mention_re(doc_id).search(unicodedata.normalize("NFC", qa_text))
        if mentioned:  # cited by number in the text -> its year must agree with the file header
            years = set(cited_years(doc_id, qa_text))
            candidates = [d for d in candidates if d.year is not None and d.year in years]
        elif not from_alias:
            # Not written in the text (e.g. an Excel ID spelled differently) and not from the
            # curated NAMED_LAW_ALIASES table -> the year cannot be checked.
            return []
    if LOCAL_ISSUER_RE.search(doc_id):
        text = _norm_place(qa_text)
        candidates = [
            d for d in candidates if d.place and re.search(rf"(?<!\w){re.escape(_norm_place(d.place))}(?!\w)", text)
        ]
    return candidates
