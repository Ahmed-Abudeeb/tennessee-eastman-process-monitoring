"""Autoencoder detector trained on fault-free data only; alarm when reconstruction error
exceeds its 99th percentile on held-out fault-free runs (same nominal FAR as PCA).

Usage: python scripts/train_autoencoder.py [--window 1] [--latent 16]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tep import config as C  # noqa: E402
from tep.common import get_scaler, save_json, save_scores, seed_everything  # noqa: E402
from tep.data import load  # noqa: E402
from tep.metrics import summarize  # noqa: E402
from tep.nets import Autoencoder, WindowDataset, fit, predict_windows  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--window", type=int, default=1)
ap.add_argument("--latent", type=int, default=16)
ap.add_argument("--epochs", type=int, default=30)
args = ap.parse_args()
seed_everything(0)
torch.set_num_threads(4)
W = args.window
tag = "ae" if W == 1 else f"ae_w{W}"

sc = get_scaler()
ff = sc.transform(np.asarray(load("ff_train")))
fit_x, val_x = ff[: C.N_FIT_RUNS], ff[C.N_FIT_RUNS:]


def index(x, stride=1):
    r, e = np.meshgrid(np.arange(len(x)), np.arange(W - 1, x.shape[1], stride), indexing="ij")
    return np.stack([r.ravel(), e.ravel(), np.zeros(r.size, int)], 1)


dl = lambda x, shuffle: torch.utils.data.DataLoader(  # noqa: E731
    WindowDataset(x, index(x), W), batch_size=512, shuffle=shuffle)
model = Autoencoder(window=W, latent=args.latent)
mse = lambda m, xb, _: torch.mean((m(xb) - xb) ** 2)  # noqa: E731
hist = fit(model, dl(fit_x, True), dl(val_x, False), mse, epochs=args.epochs, lr=1e-3, patience=5)


def score(xb):  # reconstruction error of the *newest* sample in the window (online use)
    return ((model(xb) - xb)[:, -1] ** 2).sum(-1)


val_s = predict_windows(model, torch.from_numpy(val_x), W, fn=score)
lim = float(np.nanquantile(val_s, 0.99))

ff_test = torch.from_numpy(sc.transform(np.asarray(load("ff_test"))))
s_ff = predict_windows(model, ff_test, W, fn=score)
faulty = sc.transform(np.asarray(load("faulty_test")))
s_f = np.stack([predict_windows(model, torch.from_numpy(faulty[f]), W, fn=score) for f in range(C.N_FAULTS)])
s_ff, s_f = np.nan_to_num(s_ff), np.nan_to_num(s_f)

name = "Autoencoder" if W == 1 else f"Autoencoder (window {W})"
res = summarize(name, s_ff > lim, s_f > lim, C.ONSET_TEST)
print(f"{name}: limit={lim:.2f} FAR={res['far']:.3f} mean FDR={np.mean(list(res['fdr'].values())):.3f}")
save_json({"results": [res], "limit": lim, "history": hist, "window": W, "latent": args.latent}, tag)
save_scores(tag, s_ff=s_ff, s_f=s_f, lim=lim)
torch.save({"state_dict": model.state_dict(), "window": W, "latent": args.latent, "limit": lim},
           C.MODEL_DIR / f"{tag}.pt")
