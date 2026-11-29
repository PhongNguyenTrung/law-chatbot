"""Run retrieval-only or full End-to-End evaluation for any experiment YAML config (E0..E9).

Usage:
    # Retrieval-only evaluation (Hit@k over k unique documents) on covered (69 questions) and dev (100 questions):
    python scripts/run_eval.py --config configs/e3_hybrid.yaml --mode retrieval --split covered

    # Full E2E RAG evaluation on dev (100 questions):
    python scripts/run_eval.py --config configs/e0_baseline.yaml --mode e2e --split dev
"""

from __future__ import annotations

import argparse
import gc
import json
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from lawrag.config import get_paths
from lawrag.data.res import load_split
from lawrag.eval.runner import evaluate_e2e, evaluate_retrieval, load_experiment_config
from lawrag.generation.llm import HuggingFaceGenerator
from lawrag.retrieval.factory import load_retriever_for_config
from lawrag.seed import seed_everything


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default="configs/e0_baseline.yaml")
    ap.add_argument("--mode", choices=["retrieval", "e2e"], default="e2e")
    ap.add_argument("--split", choices=["dev", "test", "covered", "covered_test"], default="dev")
    ap.add_argument("--allow-test", action="store_true", help="Required safety flag to evaluate on frozen test/covered_test splits")
    args = ap.parse_args()

    if args.split in ("test", "covered_test") and not args.allow_test:
        raise SystemExit(
            f"Refusing to run on frozen split '{args.split}' without --allow-test (AGENTS.md Rule 2)."
        )

    cfg = load_experiment_config(args.config)
    exp_id = cfg["experiment_id"]
    seed_everything(cfg.get("seed", 42))
    paths = get_paths().ensure()

    retriever, provenance = load_retriever_for_config(cfg, artifacts_dir=paths.artifacts)
    print(f"Retriever provenance: {provenance}")
    top_k = int(cfg["retrieval"].get("top_k", 5))

    if args.mode == "retrieval":
        summary = evaluate_retrieval(
            exp_id=exp_id,
            split_name=args.split,
            retrieve_fn=retriever.retrieve,
            top_k=max(top_k, 10),
            results_dir=paths.results,
            config_dict=cfg,
            allow_test=args.allow_test,
            provenance=provenance,
        )
    else:
        # Pre-retrieve split queries and offload retrieval GPU encoders before loading the LLM
        sp_df = load_split(args.split)
        q_cache = {str(q): retriever.retrieve(str(q), top_k) for q in sp_df["question"].tolist()}
        if retriever.dense_index is not None:
            retriever.dense_index._encoder = None
        if retriever.reranker is not None:
            retriever.reranker._model = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

        llm = HuggingFaceGenerator.from_config(cfg["generation"])
        summary = evaluate_e2e(
            exp_id=exp_id,
            split_name=args.split,
            retrieve_fn=lambda q, k: q_cache[q] if (k == top_k and q in q_cache) else retriever.retrieve(q, k),
            generate_fn=llm.generate_one,
            top_k=top_k,
            results_dir=paths.results,
            config_dict=cfg,
            allow_test=args.allow_test,
            provenance=provenance,
        )

    print("\n=== EVALUATION SUMMARY ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
