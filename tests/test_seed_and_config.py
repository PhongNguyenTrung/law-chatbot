"""Tests for deterministic seeding and experiment config YAML loading."""

from pathlib import Path

import numpy as np
import yaml

from lawrag.config import PROJECT_ROOT
from lawrag.seed import seed_everything


def test_seed_everything_reproducible():
    seed_everything(42)
    a = np.random.rand(5)
    seed_everything(42)
    b = np.random.rand(5)
    assert np.allclose(a, b)


def test_baseline_config_yaml_valid():
    cfg_path = Path(PROJECT_ROOT) / "configs" / "e0_baseline.yaml"
    assert cfg_path.exists()
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert cfg["experiment_id"] == "E0_baseline"
    assert cfg["seed"] == 42
    assert cfg["evaluation"]["metric_embedding_model"] == "keepitreal/vietnamese-sbert"
