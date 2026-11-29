"""FAISS dense vector index with efficient single-pass embedding & shard checkpointing.

Why this is 5-10x faster than `Baseline.ipynb`:
1. `Baseline.ipynb` called `embeddings.embed_documents(batch)` AND THEN passed raw
   texts to `FAISS.from_texts(batch, embeddings)` / `vectorstore.add_texts(..., embedding=...)`,
   causing LangChain to embed every batch TWICE.
2. Here we encode each shard ONCE with `SentenceTransformer.encode(..., batch_size=...,
   fp16/bf16)`, checkpoint each shard as `.npy` so interrupted Colab runs resume
   automatically, and add vectors directly to a `faiss.IndexFlatL2` (or `IndexFlatIP`).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from lawrag.chunking.fixed_size import CHUNKER_VERSION, Chunk
from lawrag.config import get_paths


def chunks_fingerprint(chunks: list[Chunk]) -> str:
    """Hash of (filename, text) for every chunk in order: any change in corpus or chunking changes it."""
    h = hashlib.sha256()
    for c in chunks:
        h.update(c.filename.encode("utf-8"))
        h.update(b"\0")
        h.update(c.text.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()[:16]


class DenseFaissIndex:
    """Fast FAISS index storing chunk metadata alongside L2 or Inner-Product vectors."""

    def __init__(
        self,
        embedding_model: str = "keepitreal/vietnamese-sbert",
        metric: str = "l2",
        normalize_embeddings: bool = False,
        word_segment: bool = False,
        device: str | None = None,
    ):
        self.embedding_model = embedding_model
        self.metric = metric  # "l2" matches LangChain FAISS default; "ip" for cosine with normalized vectors
        self.normalize_embeddings = normalize_embeddings
        self.word_segment = word_segment  # True for PhoBERT bi-encoders like bkai-foundation-models/vietnamese-bi-encoder
        self.device = device
        self._encoder = None
        self.index = None
        self.chunks: list[Chunk] = []
        self.chunks_fingerprint: str | None = None

    def _get_encoder(self):
        if self._encoder is None:
            from sentence_transformers import SentenceTransformer

            self._encoder = SentenceTransformer(self.embedding_model, device=self.device)
        return self._encoder

    def _prepare_texts(self, texts: list[str]) -> list[str]:
        if not self.word_segment:
            return texts
        from lawrag.index.bm25 import word_segment_vi_batch

        return word_segment_vi_batch(texts)

    def encode_texts(self, texts: list[str], batch_size: int = 256, show_progress: bool = True) -> np.ndarray:
        encoder = self._get_encoder()
        prepared = self._prepare_texts(texts)
        vecs = encoder.encode(
            prepared,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
            normalize_embeddings=self.normalize_embeddings,
        )
        return np.asarray(vecs, dtype=np.float32)

    def build(
        self,
        chunks: list[Chunk],
        index_dir: str | Path | None = None,
        batch_size: int = 256,
        shard_size: int = 25000,
        show_progress: bool = True,
    ) -> "DenseFaissIndex":
        """Encode chunks (resuming from shard checkpoints if `index_dir` is given) and build FAISS index."""
        import faiss

        self.chunks = list(chunks)
        texts = [c.text for c in self.chunks]
        n = len(texts)
        if n == 0:
            raise ValueError("Cannot build DenseFaissIndex from empty chunk list.")

        shard_dir = Path(index_dir) / "shards" if index_dir else None
        if shard_dir:
            shard_dir.mkdir(parents=True, exist_ok=True)

        all_vecs: list[np.ndarray] = []
        for start in range(0, n, shard_size):
            end = min(start + shard_size, n)
            shard_file = shard_dir / f"emb_{start:07d}_{end:07d}.npy" if shard_dir else None
            # A shard is reused only if it was encoded from exactly these chunks (and this encoder setup).
            shard_fp = (
                chunks_fingerprint(self.chunks[start:end])
                + f"|{self.embedding_model}|ne{int(self.normalize_embeddings)}|ws{int(self.word_segment)}"
            )
            fp_file = shard_file.with_suffix(".fingerprint") if shard_file else None
            vecs = None
            if shard_file and shard_file.exists() and fp_file.exists() and fp_file.read_text().strip() == shard_fp:
                vecs = np.load(shard_file)
                if vecs.shape[0] != (end - start):
                    vecs = None
            if vecs is None:
                vecs = self.encode_texts(texts[start:end], batch_size=batch_size, show_progress=show_progress)
                if shard_file:
                    np.save(shard_file, vecs)
                    fp_file.write_text(shard_fp)
            all_vecs.append(vecs)

        matrix = np.vstack(all_vecs).astype(np.float32)
        dim = matrix.shape[1]
        self.index = faiss.IndexFlatIP(dim) if self.metric == "ip" else faiss.IndexFlatL2(dim)
        self.index.add(matrix)
        self.chunks_fingerprint = chunks_fingerprint(self.chunks)

        if index_dir:
            self.save(index_dir)
        return self

    def search(self, query: str, top_k: int = 5) -> list[tuple[Chunk, float]]:
        if self.index is None:
            raise RuntimeError("Index is not built or loaded.")
        qvec = self.encode_texts([query], batch_size=1, show_progress=False)
        scores, idxs = self.index.search(qvec, top_k)
        sign = -1.0 if self.metric == "l2" else 1.0
        results: list[tuple[Chunk, float]] = []
        for idx, score in zip(idxs[0], scores[0]):
            if 0 <= idx < len(self.chunks):
                results.append((self.chunks[int(idx)], sign * float(score)))
        return results

    def search_batch(self, queries: list[str], top_k: int = 5, batch_size: int = 128) -> list[list[tuple[Chunk, float]]]:
        if self.index is None:
            raise RuntimeError("Index is not built or loaded.")
        qvecs = self.encode_texts(queries, batch_size=batch_size, show_progress=False)
        scores_mat, idxs_mat = self.index.search(qvecs, top_k)
        sign = -1.0 if self.metric == "l2" else 1.0
        batch_results: list[list[tuple[Chunk, float]]] = []
        for idxs, scores in zip(idxs_mat, scores_mat):
            row = [
                (self.chunks[int(idx)], sign * float(score))
                for idx, score in zip(idxs, scores)
                if 0 <= idx < len(self.chunks)
            ]
            batch_results.append(row)
        return batch_results

    def save(self, index_dir: str | Path) -> Path:
        import faiss

        out = Path(index_dir)
        out.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(out / "index.faiss"))
        meta = {
            "embedding_model": self.embedding_model,
            "metric": self.metric,
            "normalize_embeddings": self.normalize_embeddings,
            "word_segment": self.word_segment,
            "n_chunks": len(self.chunks),
            "chunks_fingerprint": self.chunks_fingerprint or chunks_fingerprint(self.chunks),
        }
        (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        with (out / "chunks.jsonl").open("w", encoding="utf-8") as f:
            for c in self.chunks:
                f.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")
        return out

    @classmethod
    def load(cls, index_dir: str | Path, device: str | None = None) -> "DenseFaissIndex":
        import faiss

        p = Path(index_dir)
        meta = json.loads((p / "meta.json").read_text(encoding="utf-8"))
        obj = cls(
            embedding_model=meta["embedding_model"],
            metric=meta.get("metric", "l2"),
            normalize_embeddings=meta.get("normalize_embeddings", False),
            word_segment=meta.get("word_segment", False),
            device=device,
        )
        obj.index = faiss.read_index(str(p / "index.faiss"))
        chunks: list[Chunk] = []
        with (p / "chunks.jsonl").open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    chunks.append(Chunk(**json.loads(line)))
        if len(chunks) != obj.index.ntotal or len(chunks) != meta.get("n_chunks", len(chunks)):
            raise RuntimeError(f"{p}: chunks.jsonl has {len(chunks)} rows but the index holds {obj.index.ntotal} vectors")
        obj.chunks = chunks
        obj.chunks_fingerprint = meta.get("chunks_fingerprint") or chunks_fingerprint(chunks)
        return obj

    @staticmethod
    def read_meta(index_dir: str | Path) -> dict:
        p = Path(index_dir) / "meta.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def index_dir_for_config(cfg: dict, artifacts_dir: Path | None = None) -> Path:
    """Deterministic artifact folder name for a given experiment config dict."""
    adir = artifacts_dir or get_paths().ensure().artifacts
    chk = cfg["chunking"]
    ret = cfg["retrieval"]
    emb_slug = ret["embedding_model"].replace("/", "__")
    metric = ret.get("metric", "l2")
    norm_emb = int(ret.get("normalize_embeddings", False))
    ws = int(ret.get("word_segment_dense", False))
    method = chk["method"]
    if method == "legal_structure":
        from lawrag.chunking.legal_structure import LEGAL_CHUNKER_VERSION

        chunk_tag = f"legalv{LEGAL_CHUNKER_VERSION}_w{chk.get('max_words', 200)}_o{chk.get('overlap_words', 25)}_p{int(chk.get('add_prefix', True))}"
    else:
        strip_nl = int(chk.get("strip_newlines", True))
        lc = int(chk.get("lowercase", True))
        chunk_tag = f"{method}v{CHUNKER_VERSION}_{chk.get('chunk_size', 0)}_{chk.get('chunk_overlap', 0)}_lc{lc}_sn{strip_nl}"
    ws_tag = f"_ws{ws}" if ws else ""
    name = f"faiss_{chunk_tag}_{metric}_ne{norm_emb}{ws_tag}_{emb_slug}"
    return adir / name
