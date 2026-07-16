"""
utils/io.py

Small helpers for writing training artifacts (embeddings, loss history,
evaluation metrics) to disk in a consistent place, and reading them back
for the visualization scripts / notebooks.
"""

import json
from pathlib import Path
from typing import Any, Dict

import numpy as np


def ensure_dir(path: str) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_json(data: Dict[str, Any], path: str) -> None:
    p = Path(path)
    ensure_dir(p.parent)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_embeddings(embeddings: np.ndarray, path: str) -> None:
    p = Path(path)
    ensure_dir(p.parent)
    np.save(p, embeddings)


def load_embeddings(path: str) -> np.ndarray:
    return np.load(path)