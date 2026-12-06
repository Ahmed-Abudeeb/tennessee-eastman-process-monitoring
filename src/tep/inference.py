"""Load trained models from results/models and score a full run (used by the dashboard)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from . import config as C
from .data import Scaler
from .metrics import confirmed
from .nets import Autoencoder, CNNClassifier, CNNRegressor, LSTMClassifier, predict_windows
from .pca_monitor import PCAMonitor


@dataclass
class RunScores:
    t2: np.ndarray
    spe: np.ndarray
    ae: np.ndarray
    clf_pred: np.ndarray           # predicted fault number per sample (0 = normal)
    clf_conf: np.ndarray           # softmax probability of the predicted class
    soft_sensor: np.ndarray        # estimated xmeas_38 (E in product)
    contrib: np.ndarray            # (T, 52) SPE contributions
    alarm: np.ndarray              # confirmed statistical alarm (PCA T², SPE or autoencoder over limit)
    clf_alarm: np.ndarray          # confirmed classifier warning (known fault pattern recognised)


class Monitor:
    def __init__(self, model_dir=C.MODEL_DIR, ae_tag: str = "ae_w10", clf_tag: str = "clf_cnn"):
        s = np.load(model_dir / "scaler.npz")
        self.scaler = Scaler(s["mean"], s["std"])
        self.pca = PCAMonitor.from_state(dict(np.load(model_dir / "pca.npz")))

        ae_path = model_dir / f"{ae_tag}.pt"
        if not ae_path.exists():
            ae_path = model_dir / "ae.pt"
        ck = torch.load(ae_path, weights_only=False)
        self.ae = Autoencoder(window=ck["window"], latent=ck["latent"])
        self.ae.load_state_dict(ck["state_dict"])
        self.ae_window, self.ae_lim = ck["window"], ck["limit"]

        ck = torch.load(model_dir / f"{clf_tag}.pt", weights_only=False)
        Net = CNNClassifier if ck["arch"] == "cnn" else LSTMClassifier
        self.clf = Net(n_classes=len(ck["classes"]))
        self.clf.load_state_dict(ck["state_dict"])
        self.clf_window, self.classes = ck["window"], np.array(ck["classes"])

        ck = torch.load(model_dir / "soft_sensor_cnn.pt", weights_only=False)
        self.ss = CNNRegressor(n_vars=len(ck["inputs"]))
        self.ss.load_state_dict(ck["state_dict"])
        self.ss_inputs, self.ss_window = ck["inputs"], ck["window"]
        self.ss_mean, self.ss_std = ck["y_mean"], ck["y_std"]

    @torch.no_grad()
    def score_run(self, x_raw: np.ndarray, persistence: int = 3) -> RunScores:
        """x_raw: (T, 52) raw measurements of one run. Every score at time t only uses data <= t."""
        x = self.scaler.transform(x_raw)
        t2, spe = self.pca.statistics(x)
        xt = torch.from_numpy(x[None])

        def ae_err(xb):
            return ((self.ae(xb) - xb)[:, -1] ** 2).sum(-1)

        ae = predict_windows(self.ae, xt, self.ae_window, fn=ae_err)[0]  # NaN during window warm-up
        p = predict_windows(self.clf, xt, self.clf_window, fn=lambda xb: torch.softmax(self.clf(xb), -1))[0]
        valid = ~np.isnan(p[:, 0])
        k = np.where(valid, np.nan_to_num(p).argmax(-1), 0)
        clf_pred = self.classes[k]
        clf_conf = np.where(valid, np.nan_to_num(p).max(-1), np.nan)

        xs = torch.from_numpy(np.ascontiguousarray(x[None, :, self.ss_inputs]))
        ss = predict_windows(self.ss, xs, self.ss_window)[0] * self.ss_std + self.ss_mean

        raw = (t2 > self.pca.t2_lim) | (spe > self.pca.spe_lim) | (np.nan_to_num(ae) > self.ae_lim)
        return RunScores(t2, spe, ae, clf_pred, clf_conf, ss, self.pca.contributions(x),
                         confirmed(raw, persistence), confirmed(clf_pred != 0, persistence))
