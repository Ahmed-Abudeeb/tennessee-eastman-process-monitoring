"""Small helpers shared by the training scripts."""
from __future__ import annotations

import json
import random

import numpy as np

from . import config as C
from .data import Scaler, load


def seed_everything(seed: int = 0) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass


def get_scaler() -> Scaler:
    """Scaler fitted on the 400 fault-free *fit* runs; cached to results/models/scaler.npz."""
    path = C.MODEL_DIR / "scaler.npz"
    if path.exists():
        s = np.load(path)
        return Scaler(s["mean"], s["std"])
    C.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    sc = Scaler().fit(np.asarray(load("ff_train")[: C.N_FIT_RUNS]))
    np.savez(path, **sc.state())
    return sc


def save_json(obj, name: str) -> None:
    out = C.RESULTS_DIR / "metrics"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"{name}.json", "w") as f:
        json.dump(obj, f, indent=2)


def save_scores(name: str, **arrays) -> None:
    out = C.RESULTS_DIR / "scores"
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"{name}.npz", **arrays)
