"""Loading the raw .RData files and the compact float32 arrays used everywhere else.

Processed layout (data/processed/*.npy, float32):
    ff_train.npy      (500 runs, 500 samples, 52 vars)   fault-free training
    ff_test.npy       (500 runs, 960 samples, 52 vars)   fault-free testing
    faulty_train.npy  (20 faults, R runs, 500, 52)       fault k at index k-1, onset at sample 20
    faulty_test.npy   (20 faults, R runs, 960, 52)       onset at sample 160
"""
from __future__ import annotations

import numpy as np

from .config import PROC_DIR, RAW_DIR, VARIABLES
from .rdata_stream import iter_columns

RAW_FILES = {
    "ff_train": "TEP_FaultFree_Training.RData",
    "ff_test": "TEP_FaultFree_Testing.RData",
    "faulty_train": "TEP_Faulty_Training.RData",
    "faulty_test": "TEP_Faulty_Testing.RData",
}
# Column order inside every raw file: faultNumber, simulationRun, sample, xmeas_1..41, xmv_1..11
N_META = 3


def load_raw(name: str, n_runs: int | None, faulty: bool) -> np.ndarray:
    """Stream one raw file into a (fault?, run, sample, var) float32 array, keeping runs <= n_runs."""
    path = RAW_DIR / RAW_FILES[name]
    if not path.exists():
        raise FileNotFoundError(f"{path} missing - run `python scripts/download_data.py` first")
    meta, x, keep = {}, None, None
    for j, col in iter_columns(path):
        if j < N_META:
            meta[("fault", "run", "sample")[j]] = col.astype(np.int64)
            if j == N_META - 1:
                run = meta["run"]
                keep = np.ones(len(run), bool) if n_runs is None else run <= n_runs
                # Files differ in row order (faulty testing is run-major), so sort explicitly.
                order = np.lexsort((meta["sample"][keep], run[keep], meta["fault"][keep]))
                x = np.empty((int(keep.sum()), len(VARIABLES)), np.float32)
            continue
        x[:, j - N_META] = col[keep][order]
    n_samples = int(meta["sample"].max())
    runs = len(np.unique(meta["run"][keep]))
    if faulty:
        n_f = len(np.unique(meta["fault"][keep]))
        return x.reshape(n_f, runs, n_samples, len(VARIABLES))
    return x.reshape(runs, n_samples, len(VARIABLES))


def load(name: str, mmap: bool = True) -> np.ndarray:
    path = PROC_DIR / f"{name}.npy"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing - run `python scripts/prepare_data.py` first")
    return np.load(path, mmap_mode="r" if mmap else None)


class Scaler:
    """Per-variable z-score fitted on fault-free data only (faults must not leak into the scaling)."""

    def __init__(self, mean=None, std=None):
        self.mean, self.std = mean, std

    def fit(self, x: np.ndarray) -> "Scaler":
        flat = x.reshape(-1, x.shape[-1])
        self.mean = flat.mean(0)
        self.std = flat.std(0) + 1e-8
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        return ((x - self.mean) / self.std).astype(np.float32)

    def state(self) -> dict:
        return {"mean": self.mean, "std": self.std}
