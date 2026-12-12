"""Scenario IDs are stable seed components, independent of scheduling."""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import toeplitz
from scipy.signal import lfilter

SCENARIOS = ("S1_bench", "S2_hetero_beta", "S3_skewed_conf", "S4_corr_AR1",
             "S5_high_q", "S6_sparse_conf", "S7_no_conf")


@dataclass
class Sample:
    X: np.ndarray
    y: np.ndarray
    beta: np.ndarray
    sigma_E: np.ndarray
    gamma: np.ndarray
    standardize: bool


def trial_rng(seed, scenario, rep_id):
    return np.random.default_rng([seed, SCENARIOS.index(scenario) + 1, rep_id])


def generate(scenario, rng, n=300, p=500, sigma_e=1., sigma_delta=1.):
    case = SCENARIOS.index(scenario) + 1
    q = {5: 15, 7: 0}.get(case, 3)
    beta = np.zeros(p)
    beta[:5] = {2: [2., 1.5, 1., .6, .3], 3: [1.5, 1.5, 1., 1., 1.]}.get(case, 1.)
    H = rng.standard_normal((n, q))
    gamma = rng.standard_normal((q, p))
    if case == 3:
        gamma[:, :2] *= 4.
        gamma[:, 2:] *= .5
    elif case == 6:
        for row in gamma:
            row[2 + rng.choice(p - 2, p - round(p * .1), replace=False)] = 0.
    rho = {4: .7, 7: .5}.get(case, 0.)
    sigma_E = toeplitz(rho ** np.arange(p))
    E = rng.standard_normal((n, p))
    if rho:
        E[:, 1:] *= np.sqrt(1. - rho**2)
        E = lfilter([1.], [1., -rho], E, axis=1)
    X = H @ gamma + E
    y = X @ beta + H @ rng.normal(scale=sigma_delta, size=q) + rng.normal(scale=sigma_e, size=n)
    return Sample(X, y, beta, sigma_E, gamma, case == 3)


def preprocess(X, y, standardize=False):
    X = X - X.mean(axis=0)
    scale = np.linalg.norm(X, axis=0) / np.sqrt(len(y)) if standardize else np.ones(X.shape[1])
    if np.any(scale == 0.):
        raise ValueError("Cannot standardize a constant column")
    return X / scale, y - y.mean(), scale
