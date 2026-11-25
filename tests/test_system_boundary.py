"""System code must not read the evaluation data (AGENTS.md rule 2).

The RAG system (chunking, index, retrieval, generation, app) may only see questions passed in
by the evaluation runner. It must not import the RES loader (`lawrag.data.res`) or the label
cleaning module built by reading RES answers (`lawrag.data.labels`), nor read RES files.
Corpus-only helpers in `lawrag.data.corpus` are allowed.
"""

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SYSTEM_DIRS = [ROOT / "src" / "lawrag" / d for d in ("chunking", "index", "retrieval", "generation")] + [ROOT / "app"]
SYSTEM_FILES = [ROOT / "src" / "lawrag" / "pipeline.py"]
FORBIDDEN_MODULES = {"lawrag.data.res", "lawrag.data.labels"}
FORBIDDEN_TEXT = [
    r"RES\.xlsx",
    r"\bres_xlsx\b",
    r"res_(?:dev|test|covered|covered_test)\.csv",
    r"\bNAMED_LAW_ALIASES\b",
    r"\bLAW_TITLE_VARIANTS\b",
]


def _forbidden_imports(tree: ast.AST) -> list[tuple[int, str]]:
    hits = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            hits += [(node.lineno, a.name) for a in node.names if a.name in FORBIDDEN_MODULES]
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module in FORBIDDEN_MODULES:
                hits.append((node.lineno, node.module))
            hits += [
                (node.lineno, f"{node.module}.{a.name}")
                for a in node.names
                if f"{node.module}.{a.name}" in FORBIDDEN_MODULES
            ]
        elif isinstance(node, ast.Call) and getattr(node.func, "id", getattr(node.func, "attr", "")) in {
            "import_module",
            "__import__",
        }:
            hits += [
                (node.lineno, a.value)
                for a in node.args
                if isinstance(a, ast.Constant) and a.value in FORBIDDEN_MODULES
            ]
    return hits


def check_source(text: str) -> list[str]:
    """Violations in one source file (used by the test below and its self-test)."""
    found = [f"{line}: import {name}" for line, name in _forbidden_imports(ast.parse(text))]
    for pat in FORBIDDEN_TEXT:
        found += [f"{text.count(chr(10), 0, m.start()) + 1}: {m.group(0)}" for m in re.finditer(pat, text)]
    return found


def test_system_code_does_not_touch_evaluation_data():
    violations = []
    for d in SYSTEM_DIRS:
        for py in d.rglob("*.py") if d.exists() else []:
            violations += [f"{py.relative_to(ROOT)}:{v}" for v in check_source(py.read_text(encoding="utf-8"))]
    for py in SYSTEM_FILES:
        if py.exists():
            violations += [f"{py.relative_to(ROOT)}:{v}" for v in check_source(py.read_text(encoding="utf-8"))]
    assert not violations, "System code reads evaluation data:\n" + "\n".join(violations)


def test_boundary_check_catches_known_patterns():
    assert check_source("from lawrag.data import (\n    corpus,\n    res,\n)\n")
    assert check_source("from lawrag.data.labels import extract_citations_from_text\n")
    assert check_source("import lawrag.data.res as r\n")
    assert check_source("import importlib\nimportlib.import_module('lawrag.data.labels')\n")
    assert check_source("path = 'RAG-assignment/RES.xlsx'\n")
    assert not check_source("from lawrag.data.corpus import extract_doc_numbers, load_corpus_docs\n")
