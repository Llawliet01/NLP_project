"""Load config.yaml once and resolve paths relative to the repo root."""
import random
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config() -> dict:
    with open(ROOT / "config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def path(cfg: dict, key: str) -> Path:
    return ROOT / cfg["paths"][key]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
