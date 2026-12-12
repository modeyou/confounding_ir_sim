"""Stopping scores on the common checkpoint grid."""
from time import perf_counter

import numpy as np
from sklearn.linear_model import lasso_path
from sklearn.model_selection import KFold

from .dgp import preprocess
from .ir_solvers import hadamard, implicit_lava_ir, lava_strength
from .spectral import Spectrum, balance

METHODS = {
    "Naive-IR": (None, True),
    "Vanilla-Trim-IR": ("trim_median", False),
    "CB-Trim-IR-med": ("trim_median", True),
    "CB-Trim-IR-adapt": ("trim_adaptive", True),
    "CB-Lava-IR": ("lava_spectral", True),
    "Implicit-Lava-IR": ("lava_spectral", True),
}
ORACLE, SURE, RIC, FOLD, GLOBAL, NAIVE = (
    "Oracle", "Spectral-SURE", "Spectral-RIC", "Fold-Trim CV", "Global-Trim CV", "Naive CV")
CV_FOLDS = 3


def stopping_index(rule, scores):
    """Choose the left edge of the 0.5% RIC plateau on the checkpoint grid."""
    best = np.nanargmin(scores)
    if rule == RIC:
        return np.flatnonzero(scores <= 1.005 * scores[best])[0]
    return best


class SpectralSure:
    def __init__(self, Q, design, eta, *, alpha=1e-4, active_tol=None, df_stride=1):
        if not isinstance(df_stride, int) or df_stride < 1:
            raise ValueError("df_stride must be a positive integer")
        self.active_tol = max(1e-6, 100 * alpha**2) if active_tol is None else active_tol
        if not np.isfinite(self.active_tol) or self.active_tol < 0:
            raise ValueError("active_tol must be finite and nonnegative")
        self.df_stride = df_stride
        self.w_acc = np.zeros(design.shape[1])
        self.Z = np.asfortranarray(Q.U.T @ design)
        self.weights = Q.s**2
        self.P = np.eye(len(Q.s))
        self.rate = 2*eta/len(design)
        self.trace = Q.trace2
        self.df = [0.]
        self.warning = False

    def step(self, weights):
        if self.warning:
            return
        # Screen before summation so longer blocks do not lower the cutoff.
        np.add(self.w_acc, weights, out=self.w_acc, where=weights > self.active_tol)
        if len(self.df) % self.df_stride:
            self.df.append(self.df[-1])
            return
        active = np.flatnonzero(self.w_acc)
        if active.size:
            Z = self.Z if active.size == weights.size else self.Z[:, active]
            tmp = Z.T @ self.P
            tmp *= (self.rate * self.w_acc[active])[:, None]
            self.P -= Z @ tmp
            self.w_acc.fill(0.)
        df = self.weights @ (1. - self.P.diagonal())
        if not 0 <= df <= self.trace:
            self.warning = True
            return
        self.df.append(df)

    def scores(self, t, residuals, variance):
        return self._scores(t, residuals, 2*variance)

    def scores_ric(self, t, residuals, variance, p):
        return self._scores(t, residuals, 2*variance*np.log(p))

    def _scores(self, t, residuals, penalty):
        out = np.full(len(t), np.nan)
        ok = t < len(self.df)
        df = np.asarray(self.df)[t[ok]]
        out[ok] = ((residuals[ok]**2).sum(axis=1) + penalty*df) / residuals.shape[1]
        return out


def design_pair(X, y, balanced):
    if balanced:
        A, w = balance(X)
        return A, y, w
    return X, y, 1.


def add_loss(scores, label, residual, denom):
    n = residual.shape[1]
    scores[label][:n] += np.sum(residual**2, axis=0) / (CV_FOLDS*denom)
    scores[label][n:] = np.inf


def cross_validate(sample, full, opts, rng, lasso_grid=None):
    """Fit fold transforms independently; use train units for both validation losses."""
    count = opts["steps"] // opts["eval_every"] + 1
    scores = {m: {k: np.zeros(count) for k in ((NAIVE,) if kind is None
                                                else (FOLD, NAIVE, GLOBAL))}
              for m, (kind, _) in METHODS.items()}
    lasso_losses = np.zeros_like(lasso_grid) if lasso_grid is not None else None
    limits = failures = 0
    lasso_time = 0.
    for tr, va in KFold(CV_FOLDS).split(sample.X):
        X, y, scale = preprocess(sample.X[tr], sample.y[tr], sample.standardize)
        V, v, _ = preprocess(sample.X[va], sample.y[va])
        V /= scale
        train, val = Spectrum(X), Spectrum(V)
        cached = {}
        for m, (kind, cb) in METHODS.items():
            score = scores[m]
            if kind is None:
                A, b, w = design_pair(X, y, cb)
                path = hadamard(A, b, scale=w, **opts)
            elif m == "Implicit-Lava-IR":
                path = implicit_lava_ir(X, y, rng=rng, **opts)
                limits += path.cg_limits
                Qv = val.transform(kind, lava_strength(V, rng))
            else:
                if kind not in cached:
                    Q = train.transform(kind)
                    cached[kind] = Q.apply(X), Q.apply(y), val.transform(kind)
                TX, Ty, Qv = cached[kind]
                A, b, w = design_pair(TX, Ty, cb)
                path = hadamard(A, b, scale=w, **opts)
                if m == "CB-Trim-IR-med" and lasso_grid is not None:
                    start = perf_counter()
                    coefs = lasso_path(A, b, alphas=lasso_grid, max_iter=10000)[1]
                    loss = Qv.apply(v[:, None] - (V / w) @ coefs)
                    lasso_losses += (loss**2).sum(axis=0) / Qv.trace2
                    lasso_time += perf_counter() - start
            failures += path.diverged
            residual = v[:, None] - V @ path.beta.T
            add_loss(score, NAIVE, residual, len(v))
            if kind is None:
                continue
            add_loss(score, FOLD, Qv.apply(residual), Qv.trace2)
            AX, Ay = full[m]
            A, b, w = design_pair(AX[tr], Ay[tr], cb)
            global_path = hadamard(A, b, scale=w, **opts)
            failures += global_path.diverged
            add_loss(score, GLOBAL, Ay[va, None] - AX[va] @ global_path.beta.T, len(va))
    return scores, lasso_losses, limits, failures, lasso_time
