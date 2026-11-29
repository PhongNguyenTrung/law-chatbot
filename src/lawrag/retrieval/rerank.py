"""Cross-Encoder Reranker (ADR-0002).

Scores `(query, chunk.text)` pairs jointly using a HuggingFace / SentenceTransformers CrossEncoder
(e.g. `BAAI/bge-reranker-v2-m3`, `AITeamVN/Vietnamese_Reranker`, `itdainb/PhoRanker`) to rerank
top-`candidate_k` candidates from Hybrid RRF down to top-k.
"""

from __future__ import annotations

import inspect

from lawrag.chunking.fixed_size import Chunk


class CrossEncoderReranker:
    """Lazy-loaded Cross-Encoder reranker with fp16/bf16 support across sentence-transformers v3/v4+."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-v2-m3",
        device: str | None = None,
        batch_size: int = 32,
        max_length: int = 512,
    ):
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.max_length = max_length
        self._model = None

    def _load(self):
        if self._model is None:
            import torch
            from sentence_transformers import CrossEncoder

            dtype_kwargs = {}
            if torch.cuda.is_available() and (self.device is None or self.device.startswith("cuda")):
                from lawrag.device import cuda_half_dtype

                dtype_kwargs["torch_dtype"] = cuda_half_dtype()

            init_params = inspect.signature(CrossEncoder.__init__).parameters
            ce_kwargs: dict = {"device": self.device, "max_length": self.max_length}
            if dtype_kwargs:
                if "model_kwargs" in init_params:
                    ce_kwargs["model_kwargs"] = dtype_kwargs
                elif "automodel_args" in init_params:
                    ce_kwargs["automodel_args"] = dtype_kwargs

            self._model = CrossEncoder(self.model_name, **ce_kwargs)
        return self._model

    def rerank(self, query: str, chunks: list[Chunk], top_k: int = 5) -> list[tuple[Chunk, float]]:
        if not chunks:
            return []
        model = self._load()
        pairs = [(query, c.text) for c in chunks]
        scores = model.predict(pairs, batch_size=self.batch_size, show_progress_bar=False)
        scored = sorted(zip(chunks, [float(s) for s in scores]), key=lambda x: (-x[1], x[0].chunk_id))
        return scored[:top_k]
