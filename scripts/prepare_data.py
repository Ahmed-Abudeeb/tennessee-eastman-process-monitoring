"""Convert the raw .RData tables into compact float32 numpy arrays (data/processed/).

Also writes a small demo slice (data/demo/demo_runs.npz, a few MB) that is committed to
git so the Streamlit dashboard works without downloading the 1.4 GB raw data.
"""
import gc
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tep import config as C  # noqa: E402
from tep.data import load_raw  # noqa: E402

C.PROC_DIR.mkdir(parents=True, exist_ok=True)
C.DEMO_DIR.mkdir(parents=True, exist_ok=True)

jobs = [
    ("ff_train", None, False),
    ("ff_test", C.N_FF_TEST_RUNS, False),
    ("faulty_train", C.N_FAULTY_TRAIN_RUNS, True),
    ("faulty_test", C.N_FAULTY_TEST_RUNS, True),
]
for name, n_runs, faulty in jobs:
    out = C.PROC_DIR / f"{name}.npy"
    if out.exists():
        print(f"[skip] {out.name}")
        continue
    print(f"reading {name} ...", flush=True)
    arr = load_raw(name, n_runs, faulty)
    np.save(out, arr)
    print(f"  -> {out.name} {arr.shape} {arr.nbytes / 1e6:.0f} MB")
    del arr
    gc.collect()

# Demo slice for the dashboard: the last test run of every fault + one fault-free test run.
ff_test = np.load(C.PROC_DIR / "ff_test.npy", mmap_mode="r")
faulty_test = np.load(C.PROC_DIR / "faulty_test.npy", mmap_mode="r")
demo = np.concatenate([ff_test[-1:], faulty_test[:, -1]], axis=0).astype(np.float32)  # (21, 960, 52)
np.savez_compressed(C.DEMO_DIR / "demo_runs.npz", x=demo, fault=np.arange(21), onset=C.ONSET_TEST)
print(f"demo slice: {demo.shape}")
