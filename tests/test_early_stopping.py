import numpy as np

from threadpoolctl import threadpool_limits

from src.dgp import generate, preprocess, trial_rng
from src.early_stopping import RIC, SURE, SpectralSure, stopping_index
from src.ir_solvers import hadamard
from src.spectral import Filter, Spectrum, balance


def test_identity_matches_standard_sure_and_growth():
    n = 12
    X = np.eye(n)*np.sqrt(n)
    y = X[:, 0]*2
    eta, alpha = .02, 1e-4
    sure = SpectralSure(Filter(np.eye(n), np.ones(n)), X, eta, active_tol=1e-8)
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


def test_strict_minimum_ignores_nan_and_breaks_exact_ties_by_time():
    scores = np.array([np.nan, 2.011, 2.010, 2.004, 2., 2., np.nan])
    assert stopping_index(RIC, scores) == 4
    assert stopping_index(SURE, scores) == 4
    assert stopping_index(RIC, np.array([.001, 0., 0.])) == 1


def test_block_screens_each_step_and_clears_after_update():
    obs = SpectralSure(Filter(np.eye(2), np.ones(2)), np.eye(2), .1, df_stride=5)
    for i in range(10):
        obs.step(np.array([5e-7, .5 if i < 4 else 0.]))
    np.testing.assert_allclose(obs.df, [0.]*5 + [.2]*6)


@threadpool_limits.wrap(limits=1)
def test_s1_plateau_df_stride():
    sample = generate("S1_bench", trial_rng(20261212, "S1_bench", 0))
    X, y, _ = preprocess(sample.X, sample.y)
    Q = Spectrum(X).transform("trim_median")
    A, _ = balance(Q.apply(X))
    traces = []
    for stride in (1, 5):
        obs = SpectralSure(Q, A, .02, df_stride=stride)
        path = hadamard(A, Q.apply(y), steps=1500, eval_every=15, observer=obs)
        assert not path.diverged and not obs.warning
        traces.append(np.asarray(obs.df)[900:1501:15])
    assert traces[0].min() > 1.
    assert np.max(np.abs(traces[0] - traces[1])) < .02
