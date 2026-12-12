from unittest.mock import patch

import numpy as np
import pytest
from scipy.sparse.linalg import cg

from src.baselines import coordinate_path, threshold
from src.ir_solvers import hadamard, implicit_lava_ir
from src.spectral import Spectrum, balance


def test_lava_equivalence_and_warm_start():
    rng = np.random.default_rng(88)
    X = rng.normal(size=(45, 70))
    y = 9*X[:, 0] - 4*X[:, 1] + rng.normal(size=45)
    opts = dict(steps=200, eval_every=1)
    Q = Spectrum(X).transform("lava_spectral")
    explicit = hadamard(Q.apply(X), Q.apply(y), **opts)
    implicit = implicit_lava_ir(X, y, exact_lava_svd=True, **opts)
    assert np.max(abs(explicit.beta)) > 1.
    assert implicit.cg_limits == 0
    assert np.max(abs(implicit.beta - explicit.beta)) < 1e-4
    with patch("src.ir_solvers.Spectrum", side_effect=AssertionError), \
            patch("src.ir_solvers.cg", wraps=cg) as solve:
        implicit_lava_ir(X, y, rng=rng, steps=10)
        assert solve.call_count == 10
        assert solve.call_args_list[0].kwargs["x0"] is None
        assert np.linalg.norm(solve.call_args_list[1].kwargs["x0"]) > 0


@pytest.mark.parametrize("penalty", ["MCP", "SCAD"])
def test_descent(penalty):
    rng = np.random.default_rng(654)
    X, _ = balance(rng.normal(size=(60, 85)))
    y = 1.3*X[:, 0] - X[:, 3] + rng.normal(size=60)
    trace = []
    path = coordinate_path(X, y, [.12], penalty, trace=trace)
    assert len(trace) > 2
    assert np.max(np.diff(trace)) <= 1e-10
    z = X.T @ (y-X @ path[0])/len(y)+path[0]
    np.testing.assert_allclose([threshold(v, .12, penalty) for v in z], path[0], atol=3e-6)


def test_divergence_preserves_valid_prefix():
    path = hadamard(np.eye(5), np.full(5, 1e15), steps=4, eval_every=1)
    assert path.diverged and path.t.tolist() == [0]
