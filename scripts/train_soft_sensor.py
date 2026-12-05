"""Soft sensor: estimate the E impurity in the product (xmeas_38, mol %) from cheap, fast measurements.

Why it matters: the product analyzer (a gas chromatograph) only reports every 15 min with a
15 min dead time and is expensive to maintain; a soft sensor gives a 3-min estimate from
flows, temperatures, pressures, levels and valve positions.

Inputs : xmeas_1..22 (continuous process measurements) + xmv_1..11 (valve positions) = 33 vars.
         No analyzer channel (xmeas_23..41) is used.
Target : xmeas_38 (component E in product, stream 11), as reported by the analyzer.
         Why not G (xmeas_40)? In normal operation successive G analyzer readings are
         uncorrelated (lag-1 autocorrelation -0.02): what varies is analyzer noise, which no
         model can predict. E-in-product has real process dynamics (lag-1 autocorr. 0.64).
Models : static PLS | dynamic PLS (lagged inputs, 30 min) | 1D-CNN (60 min window)
Data   : historian-like mix of normal and faulty runs (train), unseen runs (test).
"""
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.cross_decomposition import PLSRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tep import config as C  # noqa: E402
from tep.common import get_scaler, save_json, save_scores, seed_everything  # noqa: E402
from tep.data import load  # noqa: E402
from tep.nets import CNNRegressor, WindowDataset, fit, predict_windows  # noqa: E402

seed_everything(0)
torch.set_num_threads(4)
IN_IDX = list(range(22)) + list(range(41, 52))
TARGET = C.VARIABLES.index("xmeas_38")
LAGS, W_CNN = 10, 20
N_VAL = 20

sc = get_scaler()


def split(x):  # x standardized (runs, T, 52) -> inputs, target (original units)
    return np.ascontiguousarray(x[..., IN_IDX]), x[..., TARGET] * sc.std[TARGET] + sc.mean[TARGET]


ff = sc.transform(np.asarray(load("ff_train")))
ftr = sc.transform(np.asarray(load("faulty_train")))
n_fr = C.N_FAULTY_TRAIN_RUNS
tr_runs = np.concatenate([ff[: C.N_FIT_RUNS], ftr[:, : n_fr - N_VAL].reshape(-1, 500, 52)])
va_runs = np.concatenate([ff[C.N_FIT_RUNS:], ftr[:, n_fr - N_VAL:].reshape(-1, 500, 52)])
del ftr
Xtr, ytr = split(tr_runs)
Xva, yva = split(va_runs)
del tr_runs, va_runs
y_mean, y_std = ytr.mean(), ytr.std()

ff_test = sc.transform(np.asarray(load("ff_test")))
faulty_test = sc.transform(np.asarray(load("faulty_test")))
Xte_n, yte_n = split(ff_test)
Xte_f, yte_f = split(faulty_test.reshape(-1, 960, 52))
del ff_test, faulty_test


def lagged(X, lags, stride=1, start=None):
    """Stack the current and previous lags-1 samples: (runs, T', lags*V)."""
    start = lags - 1 if start is None else start
    ends = np.arange(start, X.shape[1], stride)
    return np.concatenate([X[:, ends - k] for k in range(lags)], axis=-1), ends


def metrics(y, yhat):
    y, yhat = y.ravel(), yhat.ravel()
    ok = ~np.isnan(yhat)
    y, yhat = y[ok], yhat[ok]
    rmse = float(np.sqrt(np.mean((y - yhat) ** 2)))
    return {"rmse": rmse, "mae": float(np.mean(np.abs(y - yhat))),
            "r2": float(1 - np.sum((y - yhat) ** 2) / np.sum((y - y.mean()) ** 2))}


START = W_CNN - 1  # evaluate every model on the same samples (t >= 19)
results, preds = {}, {}


def eval_model(name, f_pred):
    out = {}
    for split_name, X, y in [("normal", Xte_n, yte_n), ("faulty", Xte_f, yte_f)]:
        yhat = f_pred(X)
        out[split_name] = metrics(y[:, START:], yhat[:, START:])
        preds[f"{name}_{split_name}"] = yhat.astype(np.float32)
    results[name] = out
    print(f"{name:14s} normal RMSE {out['normal']['rmse']:.3f} R2 {out['normal']['r2']:.3f} | "
          f"faulty RMSE {out['faulty']['rmse']:.3f} R2 {out['faulty']['r2']:.3f}")


# ---------------------------------------------------------------- PLS (static and dynamic)
def train_pls(lags, stride):
    Ztr, e = lagged(Xtr, lags, stride, START)
    Zva, ev = lagged(Xva, lags, stride, START)
    best = None
    for k in (2, 5, 10, 20, 30):
        if k > Ztr.shape[-1]:
            continue
        m = PLSRegression(n_components=k, scale=False).fit(Ztr.reshape(-1, Ztr.shape[-1]), ytr[:, e].ravel())
        rmse = np.sqrt(np.mean((m.predict(Zva.reshape(-1, Zva.shape[-1])).ravel() - yva[:, ev].ravel()) ** 2))
        if best is None or rmse < best[0]:
            best = (rmse, k, m)
    print(f"  PLS lags={lags}: {best[1]} latent variables (val RMSE {best[0]:.3f})")

    def f_pred(X):
        Z, ends = lagged(X, lags, 1, START)
        out = np.full(X.shape[:2], np.nan)
        out[:, ends] = best[2].predict(Z.reshape(-1, Z.shape[-1])).reshape(Z.shape[:2])
        return out

    return f_pred, best[1]


f_static, k_static = train_pls(1, 3)
eval_model("PLS (static)", f_static)
f_dyn, k_dyn = train_pls(LAGS, 3)
eval_model("Dynamic PLS", f_dyn)

# ---------------------------------------------------------------- 1D-CNN
y_tr_n = ((ytr - y_mean) / y_std).astype(np.float32)
y_va_n = ((yva - y_mean) / y_std).astype(np.float32)


def idx(n_runs, stride):
    r, e = np.meshgrid(np.arange(n_runs), np.arange(START, 500, stride), indexing="ij")
    return np.stack([r.ravel(), e.ravel(), np.zeros(r.size, int)], 1)


dl_tr = torch.utils.data.DataLoader(WindowDataset(Xtr, idx(len(Xtr), 3), W_CNN, y_tr_n), batch_size=512, shuffle=True)
dl_va = torch.utils.data.DataLoader(WindowDataset(Xva, idx(len(Xva), 5), W_CNN, y_va_n), batch_size=2048)
model = CNNRegressor(n_vars=len(IN_IDX))
huber = torch.nn.HuberLoss(delta=1.0)  # robust to the large excursions in some faulty runs
hist = fit(model, dl_tr, dl_va, lambda m, xb, yb: huber(m(xb), yb), epochs=25, lr=2e-3, patience=5)


def f_cnn(X):
    p = predict_windows(model, torch.from_numpy(X), W_CNN)
    return p * y_std + y_mean


eval_model("1D-CNN", f_cnn)

save_json({"target": "xmeas_38 (E in product, mol %)", "inputs": [C.VARIABLES[i] for i in IN_IDX],
           "pls_components": {"static": k_static, "dynamic": k_dyn}, "lags": LAGS, "cnn_window": W_CNN,
           "results": results, "history": hist,
           "target_std_normal_test": float(yte_n.std())}, "soft_sensor")
save_scores("soft_sensor", y_normal=yte_n.astype(np.float32), y_faulty=yte_f.astype(np.float32), **preds)
torch.save({"state_dict": model.state_dict(), "inputs": IN_IDX, "window": W_CNN,
            "y_mean": float(y_mean), "y_std": float(y_std)}, C.MODEL_DIR / "soft_sensor_cnn.pt")
