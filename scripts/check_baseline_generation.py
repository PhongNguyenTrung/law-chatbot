"""Print the generation settings Baseline.ipynb really runs with.

Baseline.ipynb builds its LLM with
    HuggingFacePipeline.from_model_id("Qwen/Qwen1.5-1.8B", task="text-generation", device=0,
                                      model_kwargs={"temperature": 0, "max_length": 1024})
and calls `llm.generate([prompt], max_new_tokens=256)`. This script makes the same call and prints
the pipeline's effective generation config, model dtype and how many new tokens one call produces.
`configs/e0_baseline.yaml` copies these values.

It needs the Baseline's library versions (from the notebook's pip log), which are not project
dependencies:
    pip install "transformers==4.57.1" "langchain-huggingface==1.0.1" torch

Usage:
    python scripts/check_baseline_generation.py [--model-id Qwen/Qwen1.5-1.8B]

Any local copy of a Qwen1.5 model directory works as --model-id: the settings come from the
library defaults and `generation_config.json`, not from the weights.
"""

from __future__ import annotations

import argparse
import json


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", default="Qwen/Qwen1.5-1.8B")
    args = ap.parse_args()

    from importlib.metadata import version

    from langchain_huggingface import HuggingFacePipeline

    llm = HuggingFacePipeline.from_model_id(
        model_id=args.model_id,
        task="text-generation",
        model_kwargs={"temperature": 0, "max_length": 1024},
    )
    pipe = llm.pipeline
    g = pipe.generation_config
    prompt = "\nCâu hỏi: thủ tục mở tài khoản thanh toán?\nTrả lời ngắn gọn và chính xác nhất có thể:\n"
    out = llm.generate([prompt], max_new_tokens=256).generations[0][0].text
    n_prompt = len(pipe.tokenizer(prompt)["input_ids"])
    n_full = len(pipe(prompt, return_tensors=True)[0]["generated_token_ids"])
    report = {
        "transformers": version("transformers"),
        "langchain_huggingface": version("langchain-huggingface"),
        "pipeline_generation_config": {
            k: getattr(g, k) for k in ("max_new_tokens", "max_length", "do_sample", "temperature", "top_k", "top_p")
        },
        "model_dtype": str(pipe.model.dtype),
        "output_starts_with_prompt": out.startswith(prompt),
        "new_tokens_in_one_call": n_full - n_prompt,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
