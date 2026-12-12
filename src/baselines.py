from math import copysign

import numpy as np
from scipy.stats import norm
from sklearn.linear_model import Lasso, LassoCV
from sklearn.model_selection import KFold

from .spectral import Spectrum, balance


def lasso_cv(X, y, folds=5):
    model = LassoCV(cv=folds, fit_intercept=False, max_iter=10000).fit(X, y)
    return model.coef_, model.alpha_


def threshold(z, lam, penalty):
    u = abs(z)
    if u <= lam:
        return 0.
    if penalty == "MCP":
        value = 1.5*(u-lam) if u <= 3*lam else u
    elif penalty == "SCAD":
        if u <= 2*lam:
            value = u - lam
        elif u <= 3.7*lam:
            value = (2.7*u - 3.7*lam)/1.7
        else:
            value = u
    else:
        raise ValueError(penalty)
    return copysign(value, z)


def objective(residual, coef, lam, penalty):
    u = np.abs(coef)
    if penalty == "MCP":
        a = 3.
        cost = np.where(u <= a*lam, lam*u - u**2/(2*a), a*lam**2/2)
    else:
        a = 3.7
        middle = (-u**2 + 2*a*lam*u - lam**2)/(2*(a-1))
        cost = np.where(u <= lam, lam*u, np.where(u <= a*lam, middle, (a+1)*lam**2/2))
    return residual @ residual / (2*len(residual)) + cost.sum()


def polish(X, y, coef, residual, lam, penalty):
    # Within one signed penalty segment the stationary equations are linear.
    idx = np.flatnonzero(coef)
    if not 0 < len(idx) < len(y):
        return
    A = X[:, idx]
    old = coef[idx]
    knots = [3.] if penalty == "MCP" else [1., 3.7]
    segment = np.searchsorted(knots, np.abs(old)/lam)
    slope = [1/3, 0.] if penalty == "MCP" else [0., 1/2.7, 0.]
    intercept = [1., 0.] if penalty == "MCP" else [1., 3.7/2.7, 0.]
    gram = A.T @ A / len(y) - np.diag(np.take(slope, segment))
    rhs = A.T @ y / len(y) - lam*np.sign(old)*np.take(intercept, segment)
    try:
        candidate = np.linalg.solve(gram, rhs)
    except np.linalg.LinAlgError:
        return
    if np.any(candidate*old <= 0) or np.any(np.searchsorted(knots, abs(candidate)/lam) != segment):
        return
    r = y - A @ candidate
    if objective(r, candidate, lam, penalty) <= objective(residual, old, lam, penalty):
        coef[idx] = candidate
        residual[:] = r


def coordinate_path(X, y, lambdas, penalty, *, tol=1e-6, max_iter=20000, trace=None):
    """Unit RMS columns. Screen zero coordinates, then recheck all KKT conditions."""
    n, p = X.shape
    XT = np.ascontiguousarray(X.T)
    coef = np.zeros(p)
    residual = y.copy()
    path = np.empty((len(lambdas), p))
    for i, lam in enumerate(lambdas):
        lam = float(lam)
        for sweep in range(max_iter):
            corr = XT @ residual
            active = np.flatnonzero((coef != 0.) | (np.abs(corr) > n*lam))
            largest = 0.
            for j in active:
                x = XT[j]
                old = coef[j]
                new = threshold(float(x @ residual / n + old), lam, penalty)
                delta = new - old
                if delta:
                    residual -= delta * x
                    coef[j] = new
                    largest = max(largest, abs(delta))
            if sweep % 8 == 4 and largest > tol:
                polish(X, y, coef, residual, lam, penalty)
            if trace is not None:
                trace.append(objective(residual, coef, lam, penalty))
            if largest <= tol:
                break
        else:
            raise ArithmeticError(f"{penalty} failed to converge at lambda={lam}")
        path[i] = coef
    return path


def nonconvex_cv(X, y, penalty):
    grid = np.geomspace(1., .01, 50) * (np.max(np.abs(X.T @ y)) / len(y))
    scores = np.zeros(len(grid))
    for tr, va in KFold(5).split(X):
        train, w = balance(X[tr])
        coefs = coordinate_path(train, y[tr], grid, penalty) / w
        scores += np.mean((X[va] @ coefs.T - y[va, None])**2, axis=0)
    best = scores.argmin()
    return coordinate_path(X, y, grid[:best+1], penalty)[-1], grid[best]


def noise_variance(Q, X, y, init):
    r = Q.apply(y - X @ init)
    return r @ r / Q.trace2


def guo_ddl(X, y, init, variance, scale):
    """Algorithm 1, j=0 only. Relax the penalty to inflate the variance."""
    P = Spectrum(X[:, 1:]).transform("trim_median")
    x = P.apply(X[:, 0])
    design, _ = balance(P.apply(X[:, 1:]))
    _, start = lasso_cv(design, x, folds=10)

    def direction(lam):
        fit = Lasso(alpha=lam, fit_intercept=False, tol=1e-7, max_iter=10000)
        z = x - design @ fit.fit(design, x).coef_
        u = P.apply(z) / (z @ x)
        return u, u @ u

    u, base = direction(start)
    target = 1.25 * base
    prev = start
    best = (base, start, u)
    for lam in np.geomspace(start, 1e-4 * start, 49)[1:]:
        u, factor = direction(lam)
        if factor >= target:
            # The lower endpoint (lam) stays on the high-variance side.
            for _ in range(26):
                mid = (prev + lam)/2
                if direction(mid)[1] >= target:
                    lam = mid
                else:
                    prev = mid
            u, factor = direction(lam)
            best = (factor, lam, u)
            break
        if factor > best[0]:
            best = (factor, lam, u)
        prev = lam
    factor, lam, u = best
    estimate = (init[0] + u @ (y - X @ init)) / scale
    radius = norm.ppf(.975) * np.sqrt(variance * factor) / scale
    return dict(beta1_est=estimate, ddl_ci_length=2*radius, ddl_lambda=lam,
                ddl_variance_ratio=factor/base, ddl_unreachable=factor < target)
