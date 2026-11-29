"""GPU capability helpers shared by the generator and the reranker."""

from __future__ import annotations


def cuda_native_bf16() -> bool:
    """True only when the current CUDA GPU computes bfloat16 in hardware (compute capability >= 8.0).

    `torch.cuda.is_bf16_supported()` also returns True on Turing GPUs such as the Colab T4, where
    bfloat16 is only emulated and runs several times slower than float16. Checking the compute
    capability keeps L4/A100 (8.x/9.x) on bfloat16 and moves T4 (7.5) to float16.
    """
    import torch

    if not torch.cuda.is_available():
        return False
    major, _minor = torch.cuda.get_device_capability()
    return major >= 8


def cuda_half_dtype():
    """bfloat16 on GPUs with native support, float16 otherwise."""
    import torch

    return torch.bfloat16 if cuda_native_bf16() else torch.float16
