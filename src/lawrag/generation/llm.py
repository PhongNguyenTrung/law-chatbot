"""LLM wrapper supporting both Baseline reproduction (`Qwen/Qwen1.5-1.8B`) and Instruct models (< 4B).

Highlights the baseline bug clearly for ablation:
- In `Baseline.ipynb`, `HuggingFacePipeline.from_model_id("Qwen/Qwen1.5-1.8B", task="text-generation")`
  does NOT pass `return_full_text=False`, so HuggingFace returns `prompt + completion` as the answer!
- Setting `return_new_tokens_only: false` in `configs/e0_baseline.yaml` reproduces the exact
  baseline behaviour; setting `return_new_tokens_only: true` fixes the prompt-leakage bug.
"""

from __future__ import annotations

from lawrag.chunking.fixed_size import Chunk
from lawrag.generation.prompts import format_baseline_prompt, format_legal_prompt


class HuggingFaceGenerator:
    """Lightweight Transformers generator (< 4B parameter models) with fp16/bf16 auto-detection."""

    def __init__(
        self,
        model_id: str = "Qwen/Qwen1.5-1.8B",
        use_chat_template: bool = False,
        return_new_tokens_only: bool = False,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        prompt_style: str = "baseline",
        device: str | None = None,
    ):
        self.model_id = model_id
        self.use_chat_template = use_chat_template
        self.return_new_tokens_only = return_new_tokens_only
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.prompt_style = prompt_style
        self.device = device
        self._tokenizer = None
        self._model = None

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        if self._tokenizer.pad_token_id is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token

        if self.device:
            dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
            self._model = AutoModelForCausalLM.from_pretrained(self.model_id, torch_dtype=dtype).to(self.device)
        elif torch.cuda.is_available():
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            self._model = AutoModelForCausalLM.from_pretrained(
                self.model_id,
                torch_dtype=dtype,
                device_map="auto",
            )
        else:
            self._model = AutoModelForCausalLM.from_pretrained(
                self.model_id,
                torch_dtype=torch.float32,
            )
        self._model.eval()

    def build_prompt_text(self, question: str, chunks: list[Chunk]) -> str:
        self._load()
        if self.prompt_style == "legal" or self.use_chat_template:
            messages = format_legal_prompt(question, chunks)
            return self._tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        return format_baseline_prompt(question, chunks)

    def generate_one(self, question: str, chunks: list[Chunk]) -> str:
        import torch

        self._load()
        prompt_text = self.build_prompt_text(question, chunks)
        # No truncation: the baseline prompt ends with the question and the answer instruction, so
        # right-side truncation would drop exactly those. Qwen1.5 accepts 32k tokens, and
        # Baseline.ipynb never truncated its prompt (5 chunks x 2.000 chars at most).
        inputs = self._tokenizer(prompt_text, return_tensors="pt")
        inputs = {k: v.to(self._model.device) for k, v in inputs.items()}
        input_len = inputs["input_ids"].shape[1]

        do_sample = self.temperature > 0.0
        gen_kwargs = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": do_sample,
            "pad_token_id": self._tokenizer.pad_token_id,
        }
        if do_sample:
            gen_kwargs["temperature"] = self.temperature

        with torch.no_grad():
            output_ids = self._model.generate(**inputs, **gen_kwargs)[0]

        if self.return_new_tokens_only:
            decoded = self._tokenizer.decode(output_ids[input_len:], skip_special_tokens=True)
        else:
            decoded = self._tokenizer.decode(output_ids, skip_special_tokens=True)
        return decoded.strip()
