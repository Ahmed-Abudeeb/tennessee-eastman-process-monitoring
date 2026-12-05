"""PyTorch models: autoencoder detector, 1D-CNN / LSTM fault classifiers, CNN soft sensor."""
from __future__ import annotations

import time

import numpy as np
import torch
from torch import nn


class Autoencoder(nn.Module):
    """Dense autoencoder on a short window of standardized samples (window=1 -> static).

    Non-linear analogue of PCA: the bottleneck plays the role of the PCA scores and the
    reconstruction error plays the role of SPE.
    """

    def __init__(self, n_vars: int = 52, window: int = 1, hidden=(128, 64), latent: int = 16):
        super().__init__()
        d = n_vars * window
        enc, prev = [], d
        for h in hidden:
            enc += [nn.Linear(prev, h), nn.GELU()]
            prev = h
        enc.append(nn.Linear(prev, latent))
        dec, prev = [], latent
        for h in reversed(hidden):
            dec += [nn.Linear(prev, h), nn.GELU()]
            prev = h
        dec.append(nn.Linear(prev, d))
        self.encoder, self.decoder = nn.Sequential(*enc), nn.Sequential(*dec)
        self.window, self.n_vars = window, n_vars

    def forward(self, x):  # x: (B, window, n_vars)
        flat = x.reshape(x.shape[0], -1)
        return self.decoder(self.encoder(flat)).reshape(x.shape)


class CNNClassifier(nn.Module):
    """1D-CNN over a (window, vars) sequence: convolutions along time, variables as channels."""

    def __init__(self, n_vars: int = 52, n_classes: int = 18, width: int = 64, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(n_vars, width, 5, padding=2), nn.BatchNorm1d(width), nn.ReLU(),
            nn.Conv1d(width, 2 * width, 5, padding=2), nn.BatchNorm1d(2 * width), nn.ReLU(),
            nn.Conv1d(2 * width, 2 * width, 3, padding=1), nn.BatchNorm1d(2 * width), nn.ReLU(),
        )
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(4 * width, n_classes))

    def forward(self, x):  # (B, T, V)
        h = self.net(x.transpose(1, 2))
        # global average + max pooling over time: mean captures offsets, max captures spikes
        return self.head(torch.cat([h.mean(-1), h.amax(-1)], dim=1))


class LSTMClassifier(nn.Module):
    def __init__(self, n_vars: int = 52, n_classes: int = 18, hidden: int = 128, dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(n_vars, hidden, num_layers=2, batch_first=True, dropout=dropout)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, n_classes))

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1])


class CNNRegressor(nn.Module):
    """Soft sensor: small 1D-CNN mapping a window of cheap measurements to a composition."""

    def __init__(self, n_vars: int, width: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(n_vars, width, 5, padding=2), nn.ReLU(),
            nn.Conv1d(width, width, 5, padding=2), nn.ReLU(),
        )
        self.head = nn.Linear(2 * width, 1)

    def forward(self, x):
        h = self.net(x.transpose(1, 2))
        return self.head(torch.cat([h.mean(-1), h[..., -1]], dim=1)).squeeze(-1)


# ----------------------------------------------------------------------------- windowing
class WindowDataset(torch.utils.data.Dataset):
    """Windows cut on the fly from a (runs, samples, vars) array, so nothing is duplicated in RAM.

    index rows: (run, end_sample, label); the window is x[run, end-W+1 : end+1].
    """

    def __init__(self, x: np.ndarray, index: np.ndarray, window: int, targets: np.ndarray | None = None):
        self.x = torch.from_numpy(np.ascontiguousarray(x))
        self.index = torch.from_numpy(index.astype(np.int64))
        self.window = window
        self.targets = None if targets is None else torch.from_numpy(targets.astype(np.float32))

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        r, e, y = self.index[i]
        w = self.x[r, e - self.window + 1: e + 1]
        return w, (y if self.targets is None else self.targets[r, e])


def batched_windows(x: torch.Tensor, runs: np.ndarray, ends: np.ndarray, window: int) -> torch.Tensor:
    """Vectorised window gather: returns (len(runs), window, vars)."""
    offs = torch.arange(-window + 1, 1)
    t = torch.as_tensor(ends)[:, None] + offs[None, :]
    return x[torch.as_tensor(runs)[:, None], t]


# ----------------------------------------------------------------------------- training
def fit(model, train_loader, val_loader, loss_fn, epochs=20, lr=1e-3, weight_decay=1e-4, patience=4,
        log=print):
    """Adam + cosine schedule + early stopping on validation loss; restores the best weights."""
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best, best_state, bad, history = np.inf, None, 0, []
    for ep in range(epochs):
        t0 = time.time()
        model.train()
        tr = 0.0
        for xb, yb in train_loader:
            opt.zero_grad()
            loss = loss_fn(model, xb, yb)
            loss.backward()
            opt.step()
            tr += loss.item() * len(xb)
        tr /= len(train_loader.dataset)
        model.eval()
        with torch.no_grad():
            va = sum(loss_fn(model, xb, yb).item() * len(xb) for xb, yb in val_loader) / len(val_loader.dataset)
        sched.step()
        history.append({"epoch": ep + 1, "train_loss": tr, "val_loss": va})
        log(f"epoch {ep + 1:2d}  train {tr:.4f}  val {va:.4f}  ({time.time() - t0:.0f}s)")
        if va < best - 1e-5:
            best, bad = va, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                log("early stop")
                break
    model.load_state_dict(best_state)
    return history


@torch.no_grad()
def predict_windows(model, x: torch.Tensor, window: int, batch: int = 4096, fn=None):
    """Apply `model` to every window ending at samples window-1 .. T-1 of every run in x (R,T,V).

    Returns an array (R, T, ...) where the first window-1 samples are filled with NaN / -1.
    """
    model.eval()
    R, T, _ = x.shape
    runs, ends = np.meshgrid(np.arange(R), np.arange(window - 1, T), indexing="ij")
    runs, ends = runs.ravel(), ends.ravel()
    outs = []
    for i in range(0, len(runs), batch):
        xb = batched_windows(x, runs[i:i + batch], ends[i:i + batch], window)
        outs.append((fn or model)(xb).cpu().numpy())
    out = np.concatenate(outs)
    full = np.full((R, T) + out.shape[1:], np.nan, dtype=np.float32)
    full[runs, ends] = out
    return full
