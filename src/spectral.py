"""Thin left basis, with the identity on its orthogonal complement."""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import svd


def balance(X):
    w = np.maximum(np.linalg.norm(X, axis=0) / np.sqrt(len(X)), 1e-8)
    return X / w, w


@dataclass
class Filter:
    U: np.ndarray
    s: np.ndarray

    @property
    def trace2(self):
        return self.s @ self.s + (len(self.U) - len(self.s))

    def apply(self, x):
        weights = self.s - 1.
        if x.ndim == 2:
            weights = weights[:, None]
        return x + self.U @ (weights * (self.U.T @ x))


class Spectrum:
    def __init__(self, X):
        self.n, self.p = X.shape
        self.U, self.d, _ = svd(X, full_matrices=False)
        self.m = len(self.d)
        # The specification uses one-based order statistics, not np.median.
        self.mid = max(1, self.m // 2)
        self.median = self.d[self.mid - 1]

    def transform(self, kind, lambda2=None):
        if kind == "lava_spectral":
            tau2 = self.median**2 if lambda2 is None else self.n * lambda2
            if tau2 <= 0:
                raise ValueError("Lava requires positive ridge strength")
            return Filter(self.U, np.sqrt(tau2 / (tau2 + self.d**2)))
        if kind == "trim_median":
            k = self.mid
        elif kind == "trim_small_rho":
            k = max(1, self.m // 10)
        elif kind == "trim_adaptive":
            b = self.m / max(self.n, self.p)
            omega = .56*b**3 - .95*b**2 + 1.82*b + 1.43
            spikes = np.count_nonzero(self.d > omega * self.median)
            k = min(self.mid, max(spikes + 5, int(np.ceil(.05*self.m))))
        else:
            raise ValueError(kind)
        tau = self.d[k - 1]
        s = np.divide(tau, self.d, out=np.ones_like(self.d), where=self.d > tau)
        return Filter(self.U, s)
