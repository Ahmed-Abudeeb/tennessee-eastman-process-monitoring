"""Unit tests for metrics, PCA monitoring and the streaming RData reader."""
import gzip
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tep.metrics import confirmed, detection_delay, far, fdr_per_fault  # noqa: E402
from tep.pca_monitor import PCAMonitor  # noqa: E402
from tep.rdata_stream import iter_columns  # noqa: E402


# ------------------------------------------------------------------ metrics
def test_confirmed_requires_k_consecutive():
    raw = np.array([0, 1, 1, 0, 1, 1, 1, 1, 0], bool)
    assert confirmed(raw, 3).tolist() == [0, 0, 0, 0, 0, 0, 1, 1, 0]


def test_rates_and_delay():
    # 1 fault, 2 runs, 10 samples, onset at 4; run 0 detected from sample 6, run 1 from sample 5
    a = np.zeros((1, 2, 10), bool)
    a[0, 0, 6:] = True
    a[0, 1, 5:] = True
    assert fdr_per_fault(a, 4)[0] == pytest.approx((4 + 5) / 12)
    # confirmed (k=3) at samples 8 and 7 -> 4 and 3 samples after onset -> median 3.5 * 3 min
    assert detection_delay(a, 4)[0] == pytest.approx(10.5)
    assert far(np.zeros((3, 5), bool)) == 0.0


# ------------------------------------------------------------------ PCA
def test_pca_limits_give_nominal_false_alarm_rate():
    rng = np.random.default_rng(0)
    latent = rng.normal(size=(40_000, 3))
    x = latent @ rng.normal(size=(3, 10)) + 0.3 * rng.normal(size=(40_000, 10))
    x = (x - x.mean(0)) / x.std(0)
    pca = PCAMonitor(var_explained=0.9, alpha=0.99).fit(x[:20_000])
    assert pca.n_components == 3
    t2, spe = pca.statistics(x[20_000:])
    # i.i.d. Gaussian data: theoretical 99 % limits should give ~1 % false alarms
    assert np.mean(t2 > pca.t2_lim_theory) == pytest.approx(0.01, abs=0.004)
    assert np.mean(spe > pca.spe_lim_theory) == pytest.approx(0.01, abs=0.004)


def test_pca_spe_detects_broken_correlation():
    rng = np.random.default_rng(1)
    z = rng.normal(size=(5_000, 1))
    x = np.hstack([z, z + 0.05 * rng.normal(size=(5_000, 1))])  # two strongly correlated sensors
    pca = PCAMonitor(var_explained=0.9).fit(x)
    _, spe_ok = pca.statistics(np.array([[1.0, 1.0]]))
    _, spe_bad = pca.statistics(np.array([[1.0, -1.0]]))  # same magnitude, correlation broken
    assert spe_ok[0] < pca.spe_lim < spe_bad[0]


# ------------------------------------------------------------------ RData reader
def _write_rdata(path, name: str, columns: list[np.ndarray]) -> None:
    """Minimal RDX2/XDR writer for a list of numeric/integer vectors (mirrors R's format)."""
    out = bytearray(b"RDX2\nX\n")
    out += struct.pack(">iii", 2, 0x030303, 0x020300)
    out += struct.pack(">i", 2 | (1 << 10))                      # LISTSXP with tag
    out += struct.pack(">i", 1)                                    # SYMSXP
    out += struct.pack(">ii", 9 | (4 << 12), len(name)) + name.encode()  # CHARSXP
    out += struct.pack(">ii", 19, len(columns))                    # VECSXP
    for col in columns:
        if col.dtype.kind == "i":
            out += struct.pack(">ii", 13, len(col)) + col.astype(">i4").tobytes()
        else:
            out += struct.pack(">ii", 14, len(col)) + col.astype(">f8").tobytes()
    with gzip.open(path, "wb") as f:
        f.write(bytes(out))


def test_rdata_stream_roundtrip(tmp_path):
    cols = [np.arange(7, dtype=np.int32), np.linspace(-1, 1, 7), np.array([3.5] * 7)]
    path = tmp_path / "t.RData"
    _write_rdata(path, "my_table", cols)
    got = dict(iter_columns(path))
    assert len(got) == 3
    for j, c in enumerate(cols):
        np.testing.assert_array_equal(got[j], c)
