"""Run retrieval-only or full End-to-End evaluation for an experiment YAML config.

Usage:
    # Retrieval-only evaluation (Hit@k over k unique documents) on covered (69 questions) and dev (100 questions):
    python scripts/run_eval.py --config configs/e0_baseline.yaml --mode retrieval --split covered

    # Full E2E RAG evaluation on dev (100 questions):
    python scripts/run_eval.py --config configs/e0_baseline.yaml --mode e2e --split dev
"""

from __future__ import annotations

import argparse
import json

from lawrag.config import get_paths
from lawrag.eval.runner import evaluate_e2e, evaluate_retrieval, load_experiment_config
from lawrag.generation.llm import HuggingFaceGenerator
from lawrag.index.dense_faiss import DenseFaissIndex, index_dir_for_config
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

    idx_dir = index_dir_for_config(cfg, paths.artifacts)
    if not (idx_dir / "index.faiss").exists():
        raise FileNotFoundError(
            f"FAISS index not found at {idx_dir}. Run `python scripts/build_index.py --config {args.config}` first."
        )

    print(f"Loading FAISS index from {idx_dir}...")
    faiss_idx = DenseFaissIndex.load(idx_dir)
    top_k = int(cfg["retrieval"].get("top_k", 5))
    # Baseline.ipynb calls vectorstore.similarity_search(question, k=5) with the raw question (NOT lowercased)
    lower_query = bool(cfg["retrieval"].get("lowercase_query", False))

    if args.mode == "retrieval":
        summary = evaluate_retrieval(
            exp_id=exp_id,
            split_name=args.split,
            retrieve_fn=lambda q, k: faiss_idx.search(q.lower() if lower_query else q, top_k=k),
            top_k=max(top_k, 10),
            results_dir=paths.results,
            config_dict=cfg,
            allow_test=args.allow_test,
        )
    else:
        gen_cfg = cfg["generation"]
        llm = HuggingFaceGenerator(
            model_id=gen_cfg["model_id"],
            use_chat_template=gen_cfg.get("use_chat_template", False),
            return_new_tokens_only=gen_cfg.get("return_new_tokens_only", False),
            max_new_tokens=int(gen_cfg.get("max_new_tokens", 256)),
            temperature=float(gen_cfg.get("temperature", 0.0)),
            prompt_style=gen_cfg.get("prompt_style", "baseline"),
        )
        summary = evaluate_e2e(
            exp_id=exp_id,
            split_name=args.split,
            retrieve_fn=lambda q, k: faiss_idx.search(q.lower() if lower_query else q, top_k=k),
            generate_fn=llm.generate_one,
            top_k=top_k,
            results_dir=paths.results,
            config_dict=cfg,
            allow_test=args.allow_test,
        )

    print("\n=== EVALUATION SUMMARY ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
