import numpy as np

from src.early_stopping import SpectralSure
from src.ir_solvers import hadamard
from src.spectral import Filter


def test_identity_matches_standard_sure_and_growth():
    n = 12
    X = np.eye(n)*np.sqrt(n)
    y = X[:, 0]*2
    eta, alpha = .02, 1e-4
    sure = SpectralSure(Filter(np.eye(n), np.ones(n)), X, eta)
    path = hadamard(X, y, steps=220, eval_every=1, alpha=alpha, eta=eta, observer=sure)
    residual = y - path.beta @ X.T
    a = b = np.full(n, alpha)
    diag = np.ones(n)
    standard = []
    for r in residual:
        standard.append((r @ r + 2*(1.-diag).sum())/n)
        diag *= 1 - 2*eta*(a*a+b*b)
        a, b = a*(1+eta*r/np.sqrt(n)), b*(1-eta*r/np.sqrt(n))
    np.testing.assert_allclose(sure.scores(path.t, residual, 1.), standard, atol=1e-13, rtol=0)
    assert sure.df[0] == 0 and np.all(np.diff(sure.df) > 0)


def test_active_cutoff_and_truncation():
    sure = SpectralSure(Filter(np.eye(2), np.ones(2)), np.eye(2), .1)
    sure.step(np.array([1e-8, 1.]))
    np.testing.assert_allclose(sure.P, np.diag([1, .9]))
    sure.step(np.array([100., 100.]))
    assert sure.warning
    assert np.isnan(sure.scores(np.arange(3), np.ones((3, 2)), 1.)[-1])
    assert np.isnan(sure.scores_ric(np.arange(3), np.ones((3, 2)), 1., 5)[-1])


def test_ric_penalty_on_same_degrees_of_freedom():
    obs = SpectralSure(Filter(np.eye(2), np.array([.5, 1.])), np.eye(2), .1)
    obs.step(np.array([2., 1.]))
    residual = np.array([[1., 1.], [0., 1.]])
    # df(1) = .25 * .2 + 1 * .1 = .15
    np.testing.assert_allclose(obs.scores_ric(np.arange(2), residual, 2., 500),
                               [1., .5 + .3*np.log(500)])
