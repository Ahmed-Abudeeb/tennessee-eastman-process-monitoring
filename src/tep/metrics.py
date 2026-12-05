"""Detection metrics shared by every monitoring method.

Every detector produces an alarm array with the same shape as the data minus the variable
axis: (runs, samples) for fault-free data and (faults, runs, samples) for faulty data.
"""
from __future__ import annotations

import warnings

import numpy as np

from .config import SAMPLE_MIN


def far(alarm_ff: np.ndarray) -> float:
    """False alarm rate: fraction of fault-free samples flagged."""
    return float(np.mean(alarm_ff))


def fdr_per_fault(alarm_faulty: np.ndarray, onset: int) -> np.ndarray:
    """Fault detection rate (recall) per fault: fraction of post-onset samples flagged."""
    return alarm_faulty[:, :, onset:].mean(axis=(1, 2))


def confirmed(alarm: np.ndarray, k: int = 3) -> np.ndarray:
    """Alarm persistence rule: raise only after k consecutive raw alarms (k=3 -> 6 min).

    Standard alarm-management practice to suppress chattering alarms.
    """
    a = alarm.astype(np.int32)
    c = np.cumsum(a, axis=-1)
    shifted = np.concatenate([np.zeros_like(c[..., :k]), c[..., :-k]], axis=-1)
    return (c - shifted) >= k


def detection_delay(alarm_faulty: np.ndarray, onset: int, k: int = 3) -> np.ndarray:
    """Median delay (minutes) per fault until the first confirmed alarm after onset.

    Runs with no confirmed alarm are ignored; NaN if a fault is never detected.
    """
    conf = confirmed(alarm_faulty, k)[:, :, onset:]
    hit = conf.any(-1)
    first = np.where(hit, conf.argmax(-1), np.nan).astype(float)
    with warnings.catch_warnings():  # all-NaN rows -> NaN, handled below
        warnings.simplefilter("ignore", RuntimeWarning)
        out = np.nanmedian(first, axis=1) * SAMPLE_MIN
    out[hit.mean(1) < 0.5] = np.nan  # detected in fewer than half the runs: no meaningful delay
    return out


def summarize(name: str, alarm_ff: np.ndarray, alarm_faulty: np.ndarray, onset: int) -> dict:
    fdr = fdr_per_fault(alarm_faulty, onset)
    delay = detection_delay(alarm_faulty, onset)
    # False alarms on the fault-free stretch *before* onset in faulty runs, as a second check.
    far_pre = float(alarm_faulty[:, :, :onset].mean())
    return {
        "method": name,
        "far": far(alarm_ff),
        "far_prefault": far_pre,
        "fdr": {int(f + 1): float(v) for f, v in enumerate(fdr)},
        "delay_min": {int(f + 1): (None if np.isnan(v) else float(v)) for f, v in enumerate(delay)},
    }
