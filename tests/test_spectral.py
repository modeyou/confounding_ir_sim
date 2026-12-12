import numpy as np
import pytest

from src.spectral import Spectrum, balance


@pytest.mark.parametrize("kind", ["trim_median", "trim_adaptive", "trim_small_rho", "lava_spectral"])
@pytest.mark.parametrize("shape", [(60, 90), (75, 60)])
def test_filter_and_balance(kind, shape):
    X = np.random.default_rng(23).normal(size=shape)
    X[:, 0] *= 12
    spectrum = Spectrum(X)
    Q = spectrum.transform(kind)
    matrix = Q.apply(np.eye(len(X)))
    assert np.linalg.norm(matrix, 2) <= 1 + 1e-12
    assert np.sum(matrix**2) == pytest.approx(Q.trace2)
    A, w = balance(Q.apply(X))
    np.testing.assert_allclose(A*w, matrix @ X, atol=1e-12)
    assert np.max(abs(np.linalg.norm(A, axis=0) - np.sqrt(len(X)))) < 1e-10
    if kind.startswith("trim"):
        k = 30 if kind == "trim_median" else 6
        assert np.linalg.norm(matrix @ X, 2) == pytest.approx(spectrum.d[k-1])
