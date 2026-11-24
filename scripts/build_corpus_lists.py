"""Regenerate the corpus-derived lists used by citation extraction and label cleaning.

* src/lawrag/data/issuer_codes.txt       : issuer-code segments ("NHNN", "CP", "TTG", ...)
* src/lawrag/data/corpus_law_numbers.txt : National Assembly law numbers in the corpus ("45/2019/QH14")

Both come from export_1/ filenames and header "Số:" fields only, never from RES, so system code
may use them. They are committed so that results do not depend on whether the corpus is present.

Usage: python scripts/build_corpus_lists.py
"""

import re
from pathlib import Path

from lawrag.config import get_paths
from lawrag.data.corpus import CORPUS_LAW_NUMBERS_FILE, ISSUER_CODES_FILE, load_corpus_docs


def _write(path: Path, items: set[str]) -> None:
    header = [line for line in path.read_text(encoding="utf-8").splitlines() if line.startswith("#")]
    path.write_text("\n".join(header + sorted(items)) + "\n", encoding="utf-8")
    print(f"{len(items)} entries -> {path}")


if __name__ == "__main__":
    codes, law_numbers = set(), set()
    for doc in load_corpus_docs(get_paths().corpus_dir):
        for did in (doc.doc_id, doc.header_id or ""):
            if re.fullmatch(r"\d{1,5}/\d{4}/QH\d{1,2}", did):
                law_numbers.add(did)
            for part in did.split("/")[1:]:
                codes.update(seg for seg in part.split("-") if re.fullmatch(r"[A-ZĐ][A-ZĐ0-9]*", seg))
    _write(ISSUER_CODES_FILE, codes)
    _write(CORPUS_LAW_NUMBERS_FILE, law_numbers)
