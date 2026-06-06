"""Central config loader + global determinism.

Importing this module does not mutate global state; call ``set_global_seed()``
at the top of each entry point (audit/model/figures) to make the run
deterministic.
"""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "config" / "config.yaml"


def load_config(path: Path = CONFIG_PATH) -> dict:
    with open(path) as fh:
        return yaml.safe_load(fh)


CONFIG = load_config()
SEED = int(CONFIG.get("seed", 42))


def set_global_seed(seed: int = SEED) -> np.random.Generator:
    """Seed every RNG we rely on and return a fresh Generator."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    return np.random.default_rng(seed)


def get_path(key: str) -> Path:
    """Resolve a configured path (relative to repo root) and ensure it exists."""
    p = REPO_ROOT / CONFIG["paths"][key]
    if not p.suffix:                      # treat as a directory
        p.mkdir(parents=True, exist_ok=True)
    return p


def raw_csv_path(dataset_key: str) -> Path:
    fname = CONFIG["datasets"][dataset_key]["filename"]
    return REPO_ROOT / CONFIG["paths"]["raw_dir"] / fname
