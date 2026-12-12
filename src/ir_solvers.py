from dataclasses import dataclass

import numpy as np
from scipy.sparse.linalg import LinearOperator, cg
from sklearn.utils.extmath import randomized_svd

from .spectral import Spectrum, balance


@dataclass
class Path:
    t: np.ndarray
    beta: np.ndarray
    gamma: np.ndarray
    diverged: bool
    cg_limits: int = 0
    lambda2: float | None = None


def hadamard(X, y, *, steps=4000, alpha=1e-4, eta=.02, eval_every=10,
             scale=1., observer=None, envelope=None):
    """X is the optimization design; scale converts gamma to original units."""
    n, p = X.shape
    a = np.full(p, alpha, dtype=float)
    b = a.copy()
    grid = np.arange(0, steps + 1, eval_every)
    history = np.empty((len(grid), p))
    saved = 0
    for t in range(steps + 1):
        aa, bb = a*a, b*b
        gamma = aa - bb
        if t % eval_every == 0:
            history[saved] = gamma
            saved += 1
        if t == steps:
            break
        if observer is not None:
            observer.step(aa + bb)
        residual = y - X @ gamma
        if envelope is not None:
            residual = envelope(residual)
        change = (eta/n) * (X.T @ residual)
        a += a * change
        b -= b * change
        peak = np.maximum(np.abs(a), np.abs(b)).max()
        if not peak <= 1e4:
            break
    history = history[:saved]
    return Path(grid[:saved], history / scale, history, t < steps,
                envelope.limits if envelope else 0)


def lava_parameters(X, rng, lambda2=None):
    """Estimate ridge and column RMS from the same spike/bulk decomposition."""
    n, p = X.shape
    k = min(20, min(n, p) - 2)
    if k < 1:
        raise ValueError("Too few dimensions to estimate bulk energy")
    # sklearn expects an integer seed, not Generator.
    _, d, vt = randomized_svd(X, n_components=k, random_state=int(rng.integers(2**31)))
    tau2 = (np.vdot(X, X) - d @ d) / (min(n, p) - k)
    if tau2 <= 0:
        raise ValueError("Nonpositive bulk energy")
    ridge = tau2 if lambda2 is None else n * lambda2
    if ridge <= 0:
        raise ValueError("lambda2 must be positive")
    bulk = ridge / (ridge + tau2)
    correction = (ridge / (ridge + d**2) - bulk) * d**2
    energy = bulk * np.einsum("ij,ij->j", X, X) + correction @ (vt**2)
    return ridge/n, np.sqrt(np.maximum(energy/n, 1e-16))


def lava_strength(X, rng, exact_lava_svd=False):
    if exact_lava_svd:
        return Spectrum(X).median**2 / len(X)
    return lava_parameters(X, rng)[0]


class Envelope:
    def __init__(self, X, lambda2):
        n = len(X)
        if lambda2 <= 0:
            raise ValueError("lambda2 must be positive")
        self.operator = LinearOperator(
            (n, n), lambda v: v + X @ (X.T @ v) / (n*lambda2), dtype=float)
        self.previous = None
        self.limits = 0

    def __call__(self, residual):
        self.previous, info = cg(self.operator, residual, x0=self.previous,
                                 rtol=1e-6, atol=0., maxiter=60)
        if info < 0:
            raise ArithmeticError(f"CG failed: {info}")
        self.limits += int(info > 0)
        return self.previous


def implicit_lava_ir(X, y, *, rng=None, lambda2=None, weights=None, scale=1.,
                     exact_lava_svd=False, **kwargs):
    if exact_lava_svd:
        # Legacy unbalanced SVD reference for the gradient equivalence test only.
        if lambda2 is None:
            lambda2 = lava_strength(X, rng, exact_lava_svd=True)
        if weights is None:
            weights = 1.
    elif weights is None:
        lambda2, weights = lava_parameters(X, rng, lambda2)
    elif lambda2 is None:
        raise ValueError("Precomputed weights require matching lambda2")
    path = hadamard(X / weights, y, scale=scale * weights,
                    envelope=Envelope(X, lambda2), **kwargs)
    path.lambda2 = lambda2
    return path


def dual_gd_ir(X, y, rng, *, normalize, scale=1., warm=30, **kwargs):
    v = rng.standard_normal(X.shape[1])
    for _ in range(10):
        v = X.T @ (X @ v)
        v /= np.linalg.norm(v)
    xv = X @ v
    theta = np.zeros(X.shape[1])
    for _ in range(warm):
        theta += (.5 / (xv @ xv)) * (X.T @ (y - X @ theta))
    clean = y - X @ theta
    if normalize:
        X, w = balance(X)
        scale = scale * w
    return hadamard(X, clean, scale=scale, **kwargs)
