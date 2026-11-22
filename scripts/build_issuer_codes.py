"""Regenerate src/lawrag/data/issuer_codes.txt from the corpus (filenames + header "Số:" fields).

The list is derived from export_1/ only, never from RES, so system code may use it. It is
committed so that citation extraction gives the same result with or without the corpus.

Usage: python scripts/build_issuer_codes.py
"""

import re

from lawrag.config import get_paths
from lawrag.data.corpus import ISSUER_CODES_FILE, load_corpus_docs

if __name__ == "__main__":
    codes = set()
    for doc in load_corpus_docs(get_paths().corpus_dir):
        for did in (doc.doc_id, doc.header_id or ""):
            for part in did.split("/")[1:]:
                codes.update(seg for seg in part.split("-") if re.fullmatch(r"[A-ZĐ][A-ZĐ0-9]*", seg))
    header = [line for line in ISSUER_CODES_FILE.read_text(encoding="utf-8").splitlines() if line.startswith("#")]
    ISSUER_CODES_FILE.write_text("\n".join(header + sorted(codes)) + "\n", encoding="utf-8")
    print(f"{len(codes)} issuer codes -> {ISSUER_CODES_FILE}")
