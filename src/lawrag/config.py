"""Environment-aware paths & settings.

Works unchanged on a local machine and on Google Colab. Every path can be
overridden with an environment variable:

    LAWRAG_DATA       raw + processed data       (Colab: /content/data)
    LAWRAG_ARTIFACTS  chunks, embeddings, index  (Colab: Drive, persistent)
    LAWRAG_RESULTS    evaluation CSVs            (Colab: Drive, persistent)
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DRIVE_ROOT = Path("/content/drive/MyDrive/law-chatbot")
DATASET_DRIVE_FILE_ID = "1bBJmW2ymbKhIbvjzSI0jbLreHUG-JBPx"


def in_colab() -> bool:
    return "google.colab" in sys.modules or "COLAB_RELEASE_TAG" in os.environ


def _path_from_env(var: str, default: Path) -> Path:
    value = os.environ.get(var)
    return Path(value).expanduser() if value else default


def _default_dirs() -> tuple[Path, Path, Path]:
    if in_colab():
        return Path("/content/data"), DRIVE_ROOT / "artifacts", DRIVE_ROOT / "results"
    return PROJECT_ROOT / "data", PROJECT_ROOT / "artifacts", PROJECT_ROOT / "results"


@dataclass
class Paths:
    data: Path
    artifacts: Path
    results: Path
    res_xlsx: Path = field(default=PROJECT_ROOT / "RAG-assignment" / "RES.xlsx")

    @property
    def raw(self) -> Path:
        return self.data / "raw"

    @property
    def processed(self) -> Path:
        return self.data / "processed"

    @property
    def corpus_dir(self) -> Path:
        """Folder holding the ~16k legal .txt files (auto-detected inside raw/)."""
        override = os.environ.get("LAWRAG_CORPUS")
        if override:
            return Path(override)
        return find_corpus_dir(self.raw)

    def ensure(self) -> "Paths":
        for p in (self.data, self.raw, self.processed, self.artifacts, self.results):
            p.mkdir(parents=True, exist_ok=True)
        return self


def find_corpus_dir(root: Path) -> Path:
    """Return the directory under `root` that directly contains the most .txt files."""
    best, best_count = None, 0
    if root.exists():
        for dirpath, _dirnames, filenames in os.walk(root):
            n = sum(1 for f in filenames if f.endswith(".txt"))
            if n > best_count:
                best, best_count = Path(dirpath), n
    if best is None:
        raise FileNotFoundError(
            f"No .txt corpus found under {root}. Unzip Dataset.zip there "
            "or set LAWRAG_CORPUS."
        )
    return best


def get_paths() -> Paths:
    data, artifacts, results = _default_dirs()
    return Paths(
        data=_path_from_env("LAWRAG_DATA", data),
        artifacts=_path_from_env("LAWRAG_ARTIFACTS", artifacts),
        results=_path_from_env("LAWRAG_RESULTS", results),
    )


# ---- Baseline settings (from RAG-assignment/Baseline.ipynb) -----------------
BASELINE = {
    "embedding_model": "keepitreal/vietnamese-sbert",
    "chunk_size": 2000,
    "chunk_overlap": 50,
    "top_k": 5,
    "llm": "Qwen/Qwen1.5-1.8B",
    "max_new_tokens": 256,
}

# Embedding used to compute the Cosine metric. Kept FIXED for every experiment so
# that scores stay comparable with the baseline, whatever retriever we use.
METRIC_EMBEDDING_MODEL = "keepitreal/vietnamese-sbert"

SEED = 42
