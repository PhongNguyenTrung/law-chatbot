"""Vietnamese-aware Sparse BM25 index (ADR-0002).

Uses `bm25s` when installed (fast Cython/NumPy sparse matrix backend) and falls back to a pure-Python
NumPy-free Okapi BM25 inverted index so unit tests and local CPU runs work seamlessly even without
optional extras installed.

Tokenization preserves Vietnamese compound words via `pyvi.ViTokenizer` (when available) AND keeps
statutory document numbers like `14/2022/tt-nhnn` or `6150/tb-blđtbxh` intact as single tokens.
System-boundary safe: uses ONLY `lawrag.data.corpus` (never touches RES or `lawrag.data.labels`).
"""

from __future__ import annotations

import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from lawrag.chunking.fixed_size import Chunk
from lawrag.config import get_paths
from lawrag.data.corpus import extract_doc_numbers
from lawrag.index.dense_faiss import chunks_fingerprint

# Match Vietnamese words (including pyvi underscores) and statutory IDs with `/` or `-`.
_TOKEN_RE = re.compile(r"[0-9a-zàáảãạăằắẳẵặâầấầẩẫậèéẻẽẹêếềểễệìíỉĩịòóỏõọôốồổỗộơớờởỡợùúủũụưứừửữựỳýỷỹỵđ/_-]+", re.IGNORECASE)
_PURE_PUNCT_RE = re.compile(r"^[/_\-]+$")

_PYVI_TOKENIZE = None


def _get_pyvi():
    global _PYVI_TOKENIZE
    if _PYVI_TOKENIZE is None:
        try:
            from pyvi import ViTokenizer

            _PYVI_TOKENIZE = ViTokenizer.tokenize
        except ImportError:
            _PYVI_TOKENIZE = False
    return _PYVI_TOKENIZE if _PYVI_TOKENIZE else None


def tokenize_vi_legal(text: str, use_pyvi: bool = True) -> list[str]:
    """Tokenize Vietnamese legal text while keeping document numbers (`14/2022/tt-nhnn`) intact."""
    s = unicodedata.normalize("NFC", str(text))
    # Extract canonical document numbers before word segmentation so pyvi never splits them.
    doc_nums = [d.lower() for d in extract_doc_numbers(s)]
    if use_pyvi:
        seg = _get_pyvi()
        if seg is not None:
            s = seg(s)
    tokens = [t for t in _TOKEN_RE.findall(s.lower()) if not _PURE_PUNCT_RE.match(t)]
    # Append extracted canonical doc numbers so both raw and canonical forms match cleanly.
    if doc_nums:
        tokens.extend(doc_nums)
    return tokens


class BM25Index:
    """Sparse lexical index supporting `bm25s` (fast) with a pure-Python Okapi BM25 fallback."""

    def __init__(self, k1: float = 1.5, b: float = 0.75, use_pyvi: bool = True):
        self.k1 = k1
        self.b = b
        self.use_pyvi = use_pyvi
        self.chunks: list[Chunk] = []
        self.chunks_fingerprint: str = ""
        self._backend: str = "none"
        # bm25s backend
        self._bm25s_retriever = None
        # pure-Python Okapi BM25 fallback
        self._postings: dict[str, list[tuple[int, int]]] = {}
        self._idf: dict[str, float] = {}
        self._doc_lens: list[int] = []
        self._avgdl: float = 0.0

    def build(self, chunks: list[Chunk], index_dir: str | Path | None = None) -> "BM25Index":
        if not chunks:
            raise ValueError("Cannot build BM25Index from empty chunk list.")
        self.chunks = list(chunks)
        self.chunks_fingerprint = chunks_fingerprint(self.chunks)
        tokenized = [tokenize_vi_legal(c.text, use_pyvi=self.use_pyvi) for c in self.chunks]

        try:
            import bm25s

            retriever = bm25s.BM25(k1=self.k1, b=self.b)
            retriever.index(tokenized, show_progress=False)
            self._bm25s_retriever = retriever
            self._backend = "bm25s"
        except ImportError:
            self._build_python_index(tokenized)
            self._backend = "python"

        if index_dir:
            self.save(index_dir)
        return self

    def _build_python_index(self, tokenized: list[list[str]]) -> None:
        n_docs = len(tokenized)
        postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        doc_lens: list[int] = []
        for idx, toks in enumerate(tokenized):
            doc_lens.append(len(toks))
            for tok, tf in Counter(toks).items():
                postings[tok].append((idx, tf))
        self._postings = dict(postings)
        self._doc_lens = doc_lens
        self._avgdl = sum(doc_lens) / max(1, n_docs)
        self._idf = {
            tok: math.log((n_docs - len(plist) + 0.5) / (len(plist) + 0.5) + 1.0)
            for tok, plist in self._postings.items()
        }

    def search(self, query: str, top_k: int = 10) -> list[tuple[Chunk, float]]:
        if not self.chunks:
            raise RuntimeError("BM25Index is not built or loaded.")
        q_tokens = tokenize_vi_legal(query, use_pyvi=self.use_pyvi)
        if not q_tokens:
            return []
        k = min(top_k, len(self.chunks))

        if self._backend == "bm25s" and self._bm25s_retriever is not None:
            results, scores = self._bm25s_retriever.retrieve([q_tokens], k=k, show_progress=False)
            out: list[tuple[Chunk, float]] = []
            for idx, score in zip(results[0], scores[0]):
                sc = float(score)
                if sc > 0.0 and 0 <= int(idx) < len(self.chunks):
                    out.append((self.chunks[int(idx)], sc))
            return out

        # Pure-Python Okapi BM25 scoring over inverted postings
        scores_map: dict[int, float] = defaultdict(float)
        avgdl = self._avgdl or 1.0
        for tok in q_tokens:
            plist = self._postings.get(tok)
            if not plist:
                continue
            idf = self._idf[tok]
            for doc_idx, tf in plist:
                dl = self._doc_lens[doc_idx]
                denom = tf + self.k1 * (1.0 - self.b + self.b * dl / avgdl)
                scores_map[doc_idx] += idf * (tf * (self.k1 + 1.0)) / denom

        ranked = sorted(scores_map.items(), key=lambda x: (-x[1], x[0]))[:k]
        return [(self.chunks[idx], float(sc)) for idx, sc in ranked if sc > 0.0]

    def save(self, index_dir: str | Path) -> Path:
        out = Path(index_dir)
        out.mkdir(parents=True, exist_ok=True)
        meta = {
            "backend": self._backend,
            "k1": self.k1,
            "b": self.b,
            "use_pyvi": self.use_pyvi,
            "n_chunks": len(self.chunks),
            "chunks_fingerprint": self.chunks_fingerprint,
        }
        (out / "bm25_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        with (out / "chunks.jsonl").open("w", encoding="utf-8") as f:
            for c in self.chunks:
                f.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")
        if self._backend == "bm25s" and self._bm25s_retriever is not None:
            self._bm25s_retriever.save(str(out / "bm25s_data"))
        else:
            import pickle

            with (out / "bm25_py.pkl").open("wb") as f:
                pickle.dump(
                    {"postings": self._postings, "idf": self._idf, "doc_lens": self._doc_lens, "avgdl": self._avgdl},
                    f,
                )
        return out

    @classmethod
    def load(cls, index_dir: str | Path) -> "BM25Index":
        p = Path(index_dir)
        meta = json.loads((p / "bm25_meta.json").read_text(encoding="utf-8"))
        obj = cls(k1=meta.get("k1", 1.5), b=meta.get("b", 0.75), use_pyvi=meta.get("use_pyvi", True))
        chunks: list[Chunk] = []
        with (p / "chunks.jsonl").open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    chunks.append(Chunk(**json.loads(line)))
        obj.chunks = chunks
        obj.chunks_fingerprint = meta.get("chunks_fingerprint") or chunks_fingerprint(chunks)
        backend = meta.get("backend", "python")
        if backend == "bm25s" and (p / "bm25s_data").exists():
            import bm25s

            obj._bm25s_retriever = bm25s.BM25.load(str(p / "bm25s_data"), load_corpus=False)
            obj._backend = "bm25s"
        else:
            import pickle

            with (p / "bm25_py.pkl").open("rb") as f:
                state = pickle.load(f)
            obj._postings = state["postings"]
            obj._idf = state["idf"]
            obj._doc_lens = state["doc_lens"]
            obj._avgdl = state["avgdl"]
            obj._backend = "python"
        return obj


def bm25_dir_for_config(cfg: dict, artifacts_dir: Path | None = None) -> Path:
    """Deterministic artifact folder name for the BM25 index matching a chunking config."""
    adir = artifacts_dir or get_paths().ensure().artifacts
    chk = cfg["chunking"]
    ret = cfg["retrieval"]
    method = chk["method"]
    if method == "legal_structure":
        from lawrag.chunking.legal_structure import LEGAL_CHUNKER_VERSION

        tag = f"legalv{LEGAL_CHUNKER_VERSION}_w{chk.get('max_words', 320)}_o{chk.get('overlap_words', 40)}_p{int(chk.get('add_prefix', True))}"
    else:
        from lawrag.chunking.fixed_size import CHUNKER_VERSION

        tag = f"{method}v{CHUNKER_VERSION}_{chk.get('chunk_size', 2000)}_{chk.get('chunk_overlap', 50)}_lc{int(chk.get('lowercase', True))}"
    pyvi_flag = int(ret.get("bm25_use_pyvi", True))
    return adir / f"bm25_{tag}_pyvi{pyvi_flag}"
