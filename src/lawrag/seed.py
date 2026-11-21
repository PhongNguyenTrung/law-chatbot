"""Deterministic seeding across random, numpy, and torch (if installed)."""

from __future__ import annotations

import os
import random

import numpy as np

from lawrag.config import SEED


def seed_everything(seed: int = SEED) -> int:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible experiments."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
    return seed
