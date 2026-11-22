"""System code must not read the evaluation data (AGENTS.md rule 2).

The RAG system (chunking, index, retrieval, generation, app) may only see questions passed in
by the evaluation runner. It must not import the RES loader, read RES files, or use the label
cleaning tables that were built by reading RES answers.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SYSTEM_DIRS = [ROOT / "src" / "lawrag" / d for d in ("chunking", "index", "retrieval", "generation")] + [ROOT / "app"]
FORBIDDEN = [
    r"lawrag\.data\.res\b",
    r"from\s+lawrag\.data\s+import\s+[^\n]*\bres\b",
    r"\bload_res\b",
    r"\bload_split\b",
    r"RES\.xlsx",
    r"\bres_xlsx\b",
    r"res_(?:dev|test|covered|covered_test)\.csv",
    r"\bNAMED_LAW_ALIASES\b",
    r"\bLAW_TITLE_VARIANTS\b",
    r"\bresolve_alias\b",
]


def test_system_code_does_not_touch_evaluation_data():
    violations = []
    for d in SYSTEM_DIRS:
        for py in d.rglob("*.py") if d.exists() else []:
            text = py.read_text(encoding="utf-8")
            for pat in FORBIDDEN:
                for m in re.finditer(pat, text):
                    line = text.count("\n", 0, m.start()) + 1
                    violations.append(f"{py.relative_to(ROOT)}:{line}: {m.group(0)}")
    assert not violations, "System code reads evaluation data:\n" + "\n".join(violations)
