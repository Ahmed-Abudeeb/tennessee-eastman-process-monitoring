"""Supervised fault classifier (1D-CNN or LSTM) on 1-hour windows.

Classes: 0 = normal, plus the 17 detectable faults (3, 9, 15 excluded, see config.py).
Splits are by simulation run (never by sample) so that overlapping windows cannot leak.

Usage: python scripts/train_classifier.py --arch cnn|lstm
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tep import config as C  # noqa: E402
from tep.common import get_scaler, save_json, save_scores, seed_everything  # noqa: E402
from tep.data import load  # noqa: E402
from tep.metrics import summarize  # noqa: E402
from tep.nets import CNNClassifier, LSTMClassifier, WindowDataset, fit, predict_windows  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--arch", choices=["cnn", "lstm"], default="cnn")
ap.add_argument("--window", type=int, default=20)
ap.add_argument("--epochs", type=int, default=25)
args = ap.parse_args()
seed_everything(0)
torch.set_num_threads(4)
W = args.window
CLASSES = (0,) + C.CLASSIFIER_FAULTS            # class index -> fault number
F2C = {f: i for i, f in enumerate(CLASSES)}     # fault number -> class index
N_VAL_FAULTY = 20                               # last 20 of 100 faulty training runs -> validation

sc = get_scaler()
ff = sc.transform(np.asarray(load("ff_train")))                       # (500, 500, 52)
ftr = sc.transform(np.asarray(load("faulty_train")))                  # (20, 100, 500, 52)
x_all = np.concatenate([ff, ftr.reshape(-1, *ftr.shape[2:])])          # (2500, 500, 52)
del ftr


def build_index(split: str) -> np.ndarray:
    rows = []
    ff_runs = range(C.N_FIT_RUNS) if split == "train" else range(C.N_FIT_RUNS, 500)
    for r in ff_runs:  # normal windows
        for e in range(W - 1, 500, 8):
            rows.append((r, e, 0))
    n_fr = C.N_FAULTY_TRAIN_RUNS
    fruns = range(n_fr - N_VAL_FAULTY) if split == "train" else range(n_fr - N_VAL_FAULTY, n_fr)
    for f in C.CLASSIFIER_FAULTS:
        for r in fruns:
            run = 500 + (f - 1) * n_fr + r
            # windows lying entirely after the fault onset
            for e in range(C.ONSET_TRAIN + W - 1, 500, 4):
                rows.append((run, e, F2C[f]))
    return np.array(rows)


idx_tr, idx_va = build_index("train"), build_index("val")
print(f"train windows {len(idx_tr)}, val windows {len(idx_va)}, classes {len(CLASSES)}")
dl_tr = torch.utils.data.DataLoader(WindowDataset(x_all, idx_tr, W), batch_size=256, shuffle=True)
dl_va = torch.utils.data.DataLoader(WindowDataset(x_all, idx_va, W), batch_size=1024)

Net = CNNClassifier if args.arch == "cnn" else LSTMClassifier
model = Net(n_classes=len(CLASSES))
ce = nn.CrossEntropyLoss(label_smoothing=0.05)
loss_fn = lambda m, xb, yb: ce(m(xb), yb)  # noqa: E731
hist = fit(model, dl_tr, dl_va, loss_fn, epochs=args.epochs, lr=2e-3, patience=5)
del x_all

# ------------------------------------------------------------------ evaluation on test files
proba = lambda xb: torch.softmax(model(xb), -1)  # noqa: E731
ff_test = torch.from_numpy(sc.transform(np.asarray(load("ff_test"))))
p_ff = predict_windows(model, ff_test, W, fn=proba)                     # (500, 960, 18)
faulty = sc.transform(np.asarray(load("faulty_test")))
p_f = np.stack([predict_windows(model, torch.from_numpy(faulty[f]), W, fn=proba) for f in range(C.N_FAULTS)])
pred_ff = np.where(np.isnan(p_ff[..., 0]), 0, np.nan_to_num(p_ff).argmax(-1))
pred_f = np.where(np.isnan(p_f[..., 0]), 0, np.nan_to_num(p_f).argmax(-1))

name = "1D-CNN classifier" if args.arch == "cnn" else "LSTM classifier"
det = summarize(name, pred_ff != 0, pred_f != 0, C.ONSET_TEST)  # used as a detector: "not normal"

# classification metrics on windows fully after onset (+ all fault-free test windows)
start = C.ONSET_TEST + W - 1
y_true = [np.zeros(pred_ff[:, W - 1:].size, int)]
y_pred = [pred_ff[:, W - 1:].ravel()]
for f in C.CLASSIFIER_FAULTS:
    p = pred_f[f - 1, :, start:].ravel()
    y_true.append(np.full(p.size, F2C[f]))
    y_pred.append(p)
y_true, y_pred = np.concatenate(y_true), np.concatenate(y_pred)
K = len(CLASSES)
cm = np.zeros((K, K), int)
np.add.at(cm, (y_true, y_pred), 1)
recall = cm.diagonal() / cm.sum(1)
precision = cm.diagonal() / np.maximum(cm.sum(0), 1)
f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
# where do the excluded faults go? (fraction of post-onset windows predicted "normal")
excluded = {f: float((pred_f[f - 1, :, start:] == 0).mean()) for f in C.UNDETECTABLE_FAULTS}

cls = {
    "classes": list(CLASSES),
    "accuracy": float((y_true == y_pred).mean()),
    "macro_f1": float(f1.mean()),
    "recall": {int(c): float(r) for c, r in zip(CLASSES, recall)},
    "f1": {int(c): float(v) for c, v in zip(CLASSES, f1)},
    "confusion": cm.tolist(),
    "excluded_faults_predicted_normal": excluded,
}
print(f"{name}: accuracy {cls['accuracy']:.3f}  macro-F1 {cls['macro_f1']:.3f}  "
      f"FAR {det['far']:.3f}  mean FDR(17) {np.mean([det['fdr'][f] for f in C.CLASSIFIER_FAULTS]):.3f}")
for c, r in cls["recall"].items():
    print(f"  fault {c:2d} recall {r:.3f}")

tag = f"clf_{args.arch}"
save_json({"results": [det], "classification": cls, "history": hist, "window": W}, tag)
save_scores(tag, pred_ff=pred_ff.astype(np.int8), pred_f=pred_f.astype(np.int8),
            pnormal_ff=np.nan_to_num(p_ff[..., 0], nan=1).astype(np.float16),
            pnormal_f=np.nan_to_num(p_f[..., 0], nan=1).astype(np.float16))
torch.save({"state_dict": model.state_dict(), "arch": args.arch, "window": W, "classes": CLASSES},
           C.MODEL_DIR / f"{tag}.pt")
