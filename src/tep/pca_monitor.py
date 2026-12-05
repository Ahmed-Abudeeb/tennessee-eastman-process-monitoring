"""PCA process monitoring with Hotelling T^2 and SPE (Q) statistics.

The classic MSPC recipe (Jackson 1991; Chiang, Russell & Braatz 2001):
  * fit PCA on standardized normal-operation data,
  * T^2 measures variation *inside* the PCA model plane (unusually large but correlated moves),
  * SPE measures the residual *outside* it (the variable correlation structure has broken),
  * control limits come from the F distribution (T^2) and Jackson-Mudholkar (SPE).
"""
from __future__ import annotations

import numpy as np
from scipy import stats


class PCAMonitor:
    def __init__(self, var_explained: float = 0.90, alpha: float = 0.99):
        self.var_explained = var_explained
        self.alpha = alpha

    def fit(self, x: np.ndarray) -> "PCAMonitor":
        """x: standardized normal data, shape (n, m)."""
        n, m = x.shape
        cov = np.cov(x, rowvar=False)
        eigval, eigvec = np.linalg.eigh(cov)
        idx = np.argsort(eigval)[::-1]
        eigval, eigvec = eigval[idx], eigvec[:, idx]
        a = int(np.searchsorted(np.cumsum(eigval) / eigval.sum(), self.var_explained) + 1)
        self.n_components = a
        self.P = eigvec[:, :a]
        self.lam = eigval[:a]
        self.eigval_all = eigval

        # T^2 limit (F distribution) -- with n ~ 2e5 this is ~ chi2(a).
        self.t2_lim_theory = a * (n - 1) * (n + 1) / (n * (n - a)) * stats.f.ppf(self.alpha, a, n - a)
        # SPE limit (Jackson & Mudholkar 1979).
        res = eigval[a:]
        th1, th2, th3 = res.sum(), (res**2).sum(), (res**3).sum()
        h0 = 1 - 2 * th1 * th3 / (3 * th2**2)
        ca = stats.norm.ppf(self.alpha)
        self.spe_lim_theory = th1 * (
            ca * np.sqrt(2 * th2 * h0**2) / th1 + 1 + th2 * h0 * (h0 - 1) / th1**2
        ) ** (1 / h0)
        self.t2_lim, self.spe_lim = self.t2_lim_theory, self.spe_lim_theory
        return self

    def set_empirical_limits(self, x_val: np.ndarray) -> None:
        """Replace theoretical limits by the alpha-quantile of held-out normal data.

        TEP data are autocorrelated and not perfectly Gaussian, so theoretical limits give a
        false alarm rate that differs from 1 - alpha; empirical limits make every method
        (PCA, autoencoder) operate at the same nominal 1 % FAR, which makes the comparison fair.
        """
        t2, spe = self.statistics(x_val)
        self.t2_lim = float(np.quantile(t2, self.alpha))
        self.spe_lim = float(np.quantile(spe, self.alpha))

    def statistics(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (T^2, SPE) for standardized x of shape (..., m)."""
        t = x @ self.P
        t2 = np.sum(t**2 / self.lam, axis=-1)
        resid = x - t @ self.P.T
        spe = np.sum(resid**2, axis=-1)
        return t2, spe

    def contributions(self, x: np.ndarray) -> np.ndarray:
        """Per-variable SPE contribution (squared residual) -- used for fault isolation in the app."""
        resid = x - (x @ self.P) @ self.P.T
        return resid**2

    def state(self) -> dict:
        return {k: getattr(self, k) for k in
                ("n_components", "P", "lam", "t2_lim", "spe_lim", "t2_lim_theory", "spe_lim_theory",
                 "alpha", "eigval_all")}

    @classmethod
    def from_state(cls, s: dict) -> "PCAMonitor":
        obj = cls(alpha=float(s["alpha"]))
        for k, v in s.items():
            setattr(obj, k, v)
        obj.n_components = int(obj.n_components)
        return obj
