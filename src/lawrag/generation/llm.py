"""LLM wrapper supporting both Baseline reproduction (`Qwen/Qwen1.5-1.8B`) and Instruct models (< 4B).

What Baseline.ipynb really ran (checked with transformers 4.57.1 and langchain-huggingface 1.0.1,
the versions in its pip log; `scripts/check_baseline_generation.py` prints it):
- `llm.generate([prompt], max_new_tokens=256)`: `HuggingFacePipeline._generate` only forwards
  `kwargs["pipeline_kwargs"]`, so this `max_new_tokens` is dropped.
- `model_kwargs={"temperature": 0, "max_length": 1024}` does not reach the generation config either.
- The text-generation pipeline therefore uses its own default generation config:
  `max_new_tokens=256, do_sample=True, temperature=0.7` (plus the GenerationConfig default `top_k=50`).
  The Baseline samples; it is not greedy.
- The model loads in float32 (no `torch_dtype`), and `return_full_text=True` returns
  `prompt + completion`, built as the pipeline does: the prompt string followed by the decoded new text.
`configs/e0_baseline.yaml` sets these values; `return_new_tokens_only: true` (E0b) drops the prompt.

For Phase 4 (E6-E9):
- Enforces the hard assignment constraint `< 4_000_000_000` parameters at load time.
- Supports `dtype="bf16_or_fp16"` so Colab L4/A100 uses `bfloat16`, Colab T4 uses `float16`, and CPU uses `float32`.
- Supports `context_mode` (`"raw"` vs `"structured_reordered"`) and `repetition_penalty`.
"""

from __future__ import annotations

import copy

from lawrag.chunking.fixed_size import Chunk
from lawrag.generation.context import prepare_context_chunks
from lawrag.generation.prompts import format_baseline_prompt, format_legal_prompt

MAX_ALLOWED_LLM_PARAMS = 4_000_000_000
_DTYPES = ("float32", "bfloat16", "float16", "auto", "bf16_or_fp16")
_CONTEXT_MODES = ("raw", "structured_reordered")


def resolve_torch_dtype(dtype_name: str, device: str):
    """Resolve `dtype_name` to a `torch.dtype` or `'auto'`, adapting `bf16_or_fp16` to hardware."""
    import torch

    if dtype_name == "auto":
        return "auto"
    if dtype_name == "bf16_or_fp16":
        if device.startswith("cuda") and torch.cuda.is_available():
            from lawrag.device import cuda_half_dtype

            return cuda_half_dtype()
        return torch.float32
    return getattr(torch, dtype_name)


class HuggingFaceGenerator:
    """Transformers generator for causal LMs strictly under 4B parameters.

    `prompt_style` chooses the prompt text ("baseline" or "legal"); `use_chat_template` chooses
    whether that text is wrapped with the tokenizer chat template. The two are independent.
    """

    def __init__(
        self,
        model_id: str = "Qwen/Qwen1.5-1.8B",
        use_chat_template: bool = False,
        return_new_tokens_only: bool = False,
        max_new_tokens: int = 256,
        do_sample: bool = False,
        temperature: float = 1.0,
        top_k: int = 50,
        top_p: float = 1.0,
        repetition_penalty: float = 1.0,
        prompt_style: str = "baseline",
        context_mode: str = "raw",
        dtype: str = "float32",
        device: str | None = None,
    ):
        if prompt_style not in ("baseline", "legal"):
            raise ValueError(f"Unknown prompt_style {prompt_style!r}")
        if context_mode not in _CONTEXT_MODES:
            raise ValueError(f"Unknown context_mode {context_mode!r}; expected one of {_CONTEXT_MODES}")
        if dtype not in _DTYPES:
            raise ValueError(f"dtype must be one of {_DTYPES}, got {dtype!r}")
        if do_sample and temperature <= 0:
            raise ValueError("do_sample=True needs temperature > 0")
        self.model_id = model_id
        self.use_chat_template = use_chat_template
        self.return_new_tokens_only = return_new_tokens_only
        self.max_new_tokens = max_new_tokens
        self.do_sample = do_sample
        self.temperature = temperature
        self.top_k = top_k
        self.top_p = top_p
        self.repetition_penalty = repetition_penalty
        self.prompt_style = prompt_style
        self.context_mode = context_mode
        self.dtype = dtype
        self.device = device
        self._tokenizer = None
        self._model = None

    @classmethod
    def from_config(cls, gen_cfg: dict) -> "HuggingFaceGenerator":
        return cls(
            model_id=gen_cfg["model_id"],
            use_chat_template=bool(gen_cfg.get("use_chat_template", False)),
            return_new_tokens_only=bool(gen_cfg.get("return_new_tokens_only", False)),
            max_new_tokens=int(gen_cfg.get("max_new_tokens", 256)),
            do_sample=bool(gen_cfg.get("do_sample", False)),
            temperature=float(gen_cfg.get("temperature", 1.0)),
            top_k=int(gen_cfg.get("top_k", 50)),
            top_p=float(gen_cfg.get("top_p", 1.0)),
            repetition_penalty=float(gen_cfg.get("repetition_penalty", 1.0)),
            prompt_style=gen_cfg.get("prompt_style", "baseline"),
            context_mode=gen_cfg.get("context_mode", "raw"),
            dtype=gen_cfg.get("dtype", "float32"),
        )

    @staticmethod
    def check_param_budget(model, model_id: str = "") -> int:
        """Verify that `model` has strictly fewer than 4,000,000,000 parameters (AGENTS.md Rule 2)."""
        n_params = sum(int(p.numel()) for p in model.parameters())
        if n_params >= MAX_ALLOWED_LLM_PARAMS:
            raise ValueError(
                f"Model {model_id!r} has {n_params:,} parameters (>= 4B limit: {MAX_ALLOWED_LLM_PARAMS:,}). "
                "Assignment strictly requires an LLM under 4 billion parameters."
            )
        return n_params

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        if self._tokenizer.pad_token_id is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token

        device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = resolve_torch_dtype(self.dtype, device)
        # Loading initialises weights before reading the checkpoint, which consumes RNG state. Fork the
        # RNG so that a lazy load inside the first generate_one() does not shift that answer's sampling
        # (otherwise a resumed run would sample its first new question differently).
        cuda_devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
        # Fail fast: count parameters on the meta device (no weights allocated or downloaded).
        from transformers import AutoConfig

        with torch.device("meta"):
            self.check_param_budget(AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(self.model_id)), self.model_id)
        with torch.random.fork_rng(devices=cuda_devices):
            model = AutoModelForCausalLM.from_pretrained(self.model_id, torch_dtype=dtype)
            self.check_param_budget(model, self.model_id)
            self._model = model.to(device)
        self._model.eval()

    def load(self) -> "HuggingFaceGenerator":
        """Load tokenizer and model now (without touching the RNG state)."""
        self._load()
        return self

    def build_prompt_text(self, question: str, chunks: list[Chunk]) -> str:
        self._load()
        prepared = prepare_context_chunks(chunks, context_mode=self.context_mode)
        if self.prompt_style == "legal":
            messages = format_legal_prompt(question, prepared, context_mode=self.context_mode)
        else:
            messages = [{"role": "user", "content": format_baseline_prompt(question, prepared)}]
        if not self.use_chat_template:
            return "\n\n".join(m["content"] for m in messages)
        return self._tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def generate_one(self, question: str, chunks: list[Chunk]) -> str:
        import torch

        self._load()
        prompt_text = self.build_prompt_text(question, chunks)
        # No truncation: the prompt ends with the question and the answer instruction, so
        # right-side truncation would drop exactly those. Qwen1.5 / Qwen2.5 accept 32k tokens.
        inputs = self._tokenizer(prompt_text, return_tensors="pt")
        inputs = {k: v.to(self._model.device) for k, v in inputs.items()}

        base_gen_cfg = getattr(self._model, "generation_config", None)
        if base_gen_cfg is not None:
            gen_cfg = copy.deepcopy(base_gen_cfg)
            gen_cfg.max_new_tokens = self.max_new_tokens
            gen_cfg.do_sample = self.do_sample
            gen_cfg.pad_token_id = self._tokenizer.pad_token_id
            if self.do_sample:
                gen_cfg.temperature = self.temperature
                gen_cfg.top_k = self.top_k
                gen_cfg.top_p = self.top_p
            else:
                # Reset to canonical GenerationConfig defaults so validate() emits no warnings or NoneType errors
                gen_cfg.temperature = 1.0
                gen_cfg.top_p = 1.0
                gen_cfg.top_k = 50
            if self.repetition_penalty != 1.0:
                gen_cfg.repetition_penalty = self.repetition_penalty
            call_kwargs: dict = {"generation_config": gen_cfg}
        else:
            call_kwargs = {
                "max_new_tokens": self.max_new_tokens,
                "do_sample": self.do_sample,
                "pad_token_id": self._tokenizer.pad_token_id,
            }
            if self.do_sample:
                call_kwargs.update(temperature=self.temperature, top_k=self.top_k, top_p=self.top_p)
            if self.repetition_penalty != 1.0:
                call_kwargs["repetition_penalty"] = self.repetition_penalty

        with torch.no_grad():
            output_ids = self._model.generate(**inputs, **call_kwargs)[0]

        decode_kw = {"skip_special_tokens": True, "clean_up_tokenization_spaces": True}
        if self.use_chat_template and self.return_new_tokens_only:
            # Chat templates end on a special token boundary (`<|im_start|>assistant\n`); decode new token IDs directly.
            input_seq_len = int(inputs["input_ids"].shape[1])
            return self._tokenizer.decode(output_ids[input_seq_len:], **decode_kw).strip()

        # Exact post-processing of transformers TextGenerationPipeline for non-chat baseline reproduction (E0/E0b/E5b).
        text = self._tokenizer.decode(output_ids, **decode_kw)
        prompt_len = len(self._tokenizer.decode(inputs["input_ids"][0], **decode_kw))
        new_text = text[prompt_len:]
        return new_text if self.return_new_tokens_only else prompt_text + new_text
