"""End-to-End Vietnamese Legal RAG Pipeline (shared by CLI, Notebooks, and Phase 5 Gradio Demo).

System-boundary safe: never imports evaluation datasets or label-cleaning modules.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import yaml

from lawrag.chunking.fixed_size import Chunk
from lawrag.config import get_paths
from lawrag.generation.context import deduplicate_chunks, strip_inline_chunk_prefix
from lawrag.generation.llm import HuggingFaceGenerator
from lawrag.retrieval.factory import load_retriever_for_config


@dataclass(frozen=True)
class CitationItem:
    """Structured citation card for one retrieved legal passage."""

    rank: int
    doc_id: str
    section: str
    year: int | None
    score: float
    header: str
    body: str


@dataclass(frozen=True)
class RAGResponse:
    """Complete RAG output containing generated answer, structured citations, and latency."""

    question: str
    answer: str
    citations: list[CitationItem]
    retrieved_chunks: list[Chunk]
    latency_sec: float


class RAGPipeline:
    """Unified Retrieval + Context Integration + Generation pipeline."""

    def __init__(
        self,
        retrieve_fn: Callable[[str, int], list[tuple[Chunk, float]]],
        generate_fn: Callable[[str, list[Chunk]], str] | None = None,
        top_k: int = 5,
        provenance: dict | None = None,
    ):
        self.retrieve_fn = retrieve_fn
        self.generate_fn = generate_fn
        self.top_k = top_k
        self.provenance = provenance or {}

    @classmethod
    def from_config(
        cls,
        config_or_path: dict | str | Path,
        artifacts_dir: Path | None = None,
        corpus_dir: Path | None = None,
        load_llm: bool = True,
    ) -> "RAGPipeline":
        cfg = (
            config_or_path
            if isinstance(config_or_path, dict)
            else yaml.safe_load(Path(config_or_path).read_text(encoding="utf-8"))
        )
        paths = get_paths()
        retriever, provenance = load_retriever_for_config(
            cfg,
            artifacts_dir=artifacts_dir or paths.artifacts,
            corpus_dir=corpus_dir,
        )
        top_k = int(cfg["retrieval"].get("top_k", 5))
        prov = dict(provenance)
        gen_fn = None
        if load_llm and "generation" in cfg:
            llm = HuggingFaceGenerator.from_config(cfg["generation"])
            gen_fn = llm.generate_one
            prov["generator_model"] = cfg["generation"]["model_id"]
            prov["context_mode"] = cfg["generation"].get("context_mode", "raw")
        else:
            prov["generator_model"] = None
        return cls(
            retrieve_fn=retriever.retrieve,
            generate_fn=gen_fn,
            top_k=top_k,
            provenance=prov,
        )

    def retrieve(self, question: str, top_k: int | None = None) -> list[tuple[Chunk, float]]:
        return self.retrieve_fn(question, top_k or self.top_k)

    def answer(self, question: str, top_k: int | None = None) -> RAGResponse:
        if self.generate_fn is None:
            raise RuntimeError("RAGPipeline was initialized with load_llm=False; cannot generate answer.")
        k = top_k or self.top_k
        t0 = time.perf_counter()
        scored_chunks = self.retrieve_fn(question, k)
        chunks = [c for c, _ in scored_chunks]
        ans = self.generate_fn(question, chunks)
        elapsed = round(time.perf_counter() - t0, 3)

        citations: list[CitationItem] = []
        dedup_ids = {c.chunk_id for c in deduplicate_chunks(chunks)}
        rank_num = 0
        for chunk, score in scored_chunks:
            if chunk.chunk_id not in dedup_ids:
                continue
            rank_num += 1
            inline_meta, body = strip_inline_chunk_prefix(chunk.text)
            header = inline_meta or chunk.doc_id or chunk.filename
            citations.append(
                CitationItem(
                    rank=rank_num,
                    doc_id=chunk.doc_id,
                    section=chunk.section,
                    year=chunk.year,
                    score=round(float(score), 4),
                    header=header,
                    body=body,
                )
            )
        return RAGResponse(
            question=question,
            answer=ans.strip(),
            citations=citations,
            retrieved_chunks=chunks,
            latency_sec=elapsed,
        )
