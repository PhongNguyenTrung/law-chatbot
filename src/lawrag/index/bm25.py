"""Vietnamese-aware Sparse BM25 index (ADR-0002).

Uses `bm25s` when installed (fast Cython/NumPy sparse matrix backend) and falls back to a pure-Python
NumPy-free Okapi BM25 inverted index so unit tests and local CPU runs work seamlessly even without
optional extras installed.

Tokenization preserves Vietnamese compound words via `pyvi.ViTokenizer` (when available) AND keeps
all slash-delimited statutory document numbers (`14/2022/tt-nhnn`, `6150/tb-blđtbxh`, `45/2019/qh14`)
and dates (`30/4`, `01/01/2025`) intact even when `pyvi` splits around `/`.
System-boundary safe: uses ONLY `lawrag.data.corpus` (never touches RES or `lawrag.data.labels`).
"""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import re
import unicodedata
import warnings
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from tqdm import tqdm

# Prevent `bm25s` (`bm25s/selection.py`) from initializing JAX on CUDA when Colab has `jax` pre-installed:
# otherwise JAX XLA pre-allocates 75% (~16.5 GiB on L4) of GPU VRAM at `import bm25s` time!
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

from lawrag.chunking.fixed_size import Chunk
from lawrag.config import get_paths
from lawrag.data.corpus import extract_doc_numbers
from lawrag.index.dense_faiss import chunks_fingerprint

# Bump whenever tokenization rules change so `bm25_dir_for_config` never reuses a stale index.
BM25_VERSION = 3

_UNICODE_DASH_RE = re.compile(r"[\u2010-\u2015\u2212]")
_TOKEN_RE = re.compile(
    r"[0-9a-zàáảãạăằắẳẵặâầấầẩẫậèéẻẽẹêếềểễệìíỉĩịòóỏõọôốồổỗộơớờởỡợùúủũụưứừửữựỳýỷỹỵđ/_-]+",
    re.IGNORECASE,
)
_PURE_PUNCT_RE = re.compile(r"^[/_\-]+$")
# Preserve any slash-delimited code or date (e.g. "14/2022/tt-nhnn", "6150/tb-blđtbxh", "30/4")
# that `pyvi.ViTokenizer` would otherwise split around `/`.
_SLASH_CODE_RE = re.compile(
    r"(?<![\w/])(\d+[0-9a-zàáảãạăằắẳẵặâầấầẩẫậèéẻẽẹêếềểễệìíỉĩịòóỏõọôốồổỗộơớờởỡợùúủũụưứừửữựỳýỷỹỵđ/_-]*"
    r"/[0-9a-zàáảãạăằắẳẵặâầấầẩẫậèéẻẽẹêếềểễệìíỉĩịòóỏõọôốồổỗộơớờởỡợùúủũụưứừửữựỳýỷỹỵđ/_-]+)(?![\w/])",
    re.IGNORECASE,
)

_PYVI_TOKENIZE = None


def _get_pyvi():
    global _PYVI_TOKENIZE
    if _PYVI_TOKENIZE is None:
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=SyntaxWarning)
                from pyvi import ViTokenizer

            _PYVI_TOKENIZE = ViTokenizer.tokenize
        except ImportError:
            _PYVI_TOKENIZE = False
    return _PYVI_TOKENIZE if _PYVI_TOKENIZE else None


def word_segment_vi(text: str) -> str:
    """Apply `pyvi.ViTokenizer.tokenize` if installed, else return NFC + ASCII-hyphen text."""
    s = _UNICODE_DASH_RE.sub("-", unicodedata.normalize("NFC", str(text)))
    seg = _get_pyvi()
    return seg(s) if seg is not None else s


def _word_segment_chunk_batch(texts: list[str]) -> list[str]:
    return [word_segment_vi(t) for t in texts]


def word_segment_vi_batch(texts: list[str]) -> list[str]:
    """Word-segment a list of texts, using `spawn` multiprocessing when `texts` is a large corpus shard."""
    if _PYVI_TOKENIZE is False or len(texts) < 2000:
        return [word_segment_vi(t) for t in texts]
    import importlib.util

    if importlib.util.find_spec("pyvi") is None:
        return [word_segment_vi(t) for t in texts]
    n_workers = min(os.cpu_count() or 2, 8)
    if n_workers <= 1:
        return [word_segment_vi(t) for t in texts]
    batch_sz = 2000
    batches = [texts[i : i + batch_sz] for i in range(0, len(texts), batch_sz)]
    out: list[str] = []
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as pool:
        for part in pool.map(_word_segment_chunk_batch, batches):
            out.extend(part)
    return out


def tokenize_vi_legal(text: str, use_pyvi: bool = True) -> list[str]:
    """Tokenize Vietnamese legal text while keeping document numbers & slash codes intact."""
    s = _UNICODE_DASH_RE.sub("-", unicodedata.normalize("NFC", str(text)))
    # Extract canonical document numbers + raw slash codes BEFORE `pyvi` splits around `/`.
    preserved: list[str] = []
    for code in _SLASH_CODE_RE.findall(s):
        low = code.strip("/_-").lower()
        if "/" in low and low not in preserved:
            preserved.append(low)
    for doc_num in extract_doc_numbers(s):
        low = doc_num.lower()
        if low not in preserved:
            preserved.append(low)

    if use_pyvi:
        seg = _get_pyvi()
        if seg is not None:
            s = seg(s)

    tokens = [t for t in _TOKEN_RE.findall(s.lower()) if not _PURE_PUNCT_RE.match(t)]
    existing = set(tokens)
    for code in preserved:
        if code not in existing:
            tokens.append(code)
            existing.add(code)
    return tokens


def _has_pyvi() -> bool:
    import importlib.util

    return _PYVI_TOKENIZE is not False and importlib.util.find_spec("pyvi") is not None


def _tokenize_batch_pyvi(texts: list[str]) -> list[list[str]]:
    return [tokenize_vi_legal(t, use_pyvi=True) for t in texts]


def _build_bm25s_tokenized(texts: list[str], use_pyvi: bool) -> tuple[list[np.ndarray], dict[str, int]]:
    """Tokenize `texts` straight into compact `int32` ID arrays (`< 500 MB` RAM for 682k chunks vs `~10 GB` strings)."""
    vocab: dict[str, int] = {}
    doc_ids: list[np.ndarray] = []
    show_bar = len(texts) >= 4000

    if not use_pyvi or not _has_pyvi() or len(texts) < 4000:
        for t in tqdm(texts, desc="BM25 tokenize", disable=not show_bar):
            toks = tokenize_vi_legal(t, use_pyvi=use_pyvi)
            doc_ids.append(np.asarray([vocab.setdefault(w, len(vocab)) for w in toks], dtype=np.int32))
        return doc_ids, vocab

    n_workers = min(os.cpu_count() or 2, 8)
    batch_sz = 2000
    batches = [texts[i : i + batch_sz] for i in range(0, len(texts), batch_sz)]
    if n_workers <= 1:
        for batch in tqdm(batches, desc="BM25 tokenize", disable=not show_bar):
            for toks in _tokenize_batch_pyvi(batch):
                doc_ids.append(np.asarray([vocab.setdefault(w, len(vocab)) for w in toks], dtype=np.int32))
        return doc_ids, vocab

    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as pool:
        for part in tqdm(pool.map(_tokenize_batch_pyvi, batches), total=len(batches), desc="BM25 tokenize"):
            for toks in part:
                doc_ids.append(np.asarray([vocab.setdefault(w, len(vocab)) for w in toks], dtype=np.int32))
    return doc_ids, vocab


class BM25Index:
    """Sparse lexical index supporting `bm25s` (fast) with a pure-Python Okapi BM25 fallback."""

    def __init__(self, k1: float = 1.5, b: float = 0.75, use_pyvi: bool = True):
        self.k1 = k1
        self.b = b
        self.use_pyvi = use_pyvi
        self.chunks: list[Chunk] = []
        self.chunks_fingerprint: str = ""
        self._backend: str = "none"
        self._bm25s_retriever = None
        self._postings: dict[str, list[tuple[int, int]]] = {}
        self._idf: dict[str, float] = {}
        self._doc_lens: list[int] = []
        self._avgdl: float = 0.0

    def _tokenize_corpus(self, texts: list[str]) -> list[list[str]]:
        if not self.use_pyvi or not _has_pyvi() or len(texts) < 4000:
            return [tokenize_vi_legal(t, use_pyvi=self.use_pyvi) for t in texts]
        n_workers = min(os.cpu_count() or 2, 8)
        if n_workers <= 1:
            return [tokenize_vi_legal(t, use_pyvi=True) for t in texts]
        batch_sz = 2000
        batches = [texts[i : i + batch_sz] for i in range(0, len(texts), batch_sz)]
        out: list[list[str]] = []
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as pool:
            for part in pool.map(_tokenize_batch_pyvi, batches):
                out.extend(part)
        return out

    def build(self, chunks: list[Chunk], index_dir: str | Path | None = None) -> "BM25Index":
        if not chunks:
            raise ValueError("Cannot build BM25Index from empty chunk list.")
        self.chunks = list(chunks)
        self.chunks_fingerprint = chunks_fingerprint(self.chunks)
        texts = [c.text for c in self.chunks]

        try:
            import bm25s
            from bm25s.tokenization import Tokenized

            doc_ids, vocab = _build_bm25s_tokenized(texts, use_pyvi=self.use_pyvi)
            del texts
            retriever = bm25s.BM25(k1=self.k1, b=self.b)
            retriever.index(Tokenized(ids=doc_ids, vocab=vocab), show_progress=len(self.chunks) >= 4000)
            del doc_ids, vocab
            self._bm25s_retriever = retriever
            self._backend = "bm25s"
        except ImportError:
            tokenized = self._tokenize_corpus(texts)
            del texts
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
        with (out / "chunks.jsonl").open("w", encoding="utf-8", buffering=8 * 1024 * 1024) as f:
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
        meta = {
            "bm25_version": BM25_VERSION,
            "backend": self._backend,
            "k1": self.k1,
            "b": self.b,
            "use_pyvi": self.use_pyvi,
            "n_chunks": len(self.chunks),
            "chunks_fingerprint": self.chunks_fingerprint,
        }
        tmp_meta = out / "bm25_meta.json.tmp"
        tmp_meta.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp_meta, out / "bm25_meta.json")
        return out

    @staticmethod
    def read_meta(index_dir: str | Path) -> dict:
        p = Path(index_dir) / "bm25_meta.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}

    @classmethod
    def load(cls, index_dir: str | Path, shared_chunks: list[Chunk] | None = None) -> "BM25Index":
        p = Path(index_dir)
        meta = json.loads((p / "bm25_meta.json").read_text(encoding="utf-8"))
        obj = cls(k1=meta.get("k1", 1.5), b=meta.get("b", 0.75), use_pyvi=meta.get("use_pyvi", True))
        if shared_chunks is not None and len(shared_chunks) == meta.get("n_chunks", -1):
            chunks = list(shared_chunks)
        else:
            chunks = []
            with (p / "chunks.jsonl").open("r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        chunks.append(Chunk(**json.loads(line)))
        if len(chunks) != meta.get("n_chunks", len(chunks)):
            raise RuntimeError(f"{p}: chunks.jsonl has {len(chunks)} rows but bm25_meta.json expects {meta.get('n_chunks')}")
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
    """Deterministic artifact folder name for the BM25 index matching a chunking & BM25 config."""
    adir = artifacts_dir or get_paths().ensure().artifacts
    chk = cfg["chunking"]
    ret = cfg["retrieval"]
    method = chk["method"]
    if method == "legal_structure":
        from lawrag.chunking.legal_structure import LEGAL_CHUNKER_VERSION

        tag = f"legalv{LEGAL_CHUNKER_VERSION}_w{chk.get('max_words', 200)}_o{chk.get('overlap_words', 25)}_p{int(chk.get('add_prefix', True))}"
    else:
        from lawrag.chunking.fixed_size import CHUNKER_VERSION

        tag = (
            f"{method}v{CHUNKER_VERSION}_{chk.get('chunk_size', 2000)}_{chk.get('chunk_overlap', 50)}"
            f"_lc{int(chk.get('lowercase', True))}_sn{int(chk.get('strip_newlines', True))}"
        )
    pyvi_flag = int(ret.get("bm25_use_pyvi", True))
    k1 = float(ret.get("bm25_k1", 1.5))
    b = float(ret.get("bm25_b", 0.75))
    return adir / f"bm25v{BM25_VERSION}_{tag}_k{k1:g}_b{b:g}_pyvi{pyvi_flag}"
