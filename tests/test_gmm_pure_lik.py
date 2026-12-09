import numpy as np
import pytest
from scipy.stats import norm

from src.preprocessing.gmm_likelihood import PureLikelihoodGMM


def test_pure_density_and_thresholds():
    rng = np.random.default_rng(36)
    labels = np.repeat(np.arange(3), [400, 140, 100])
    z = rng.normal(np.array([3, 0, -3])[labels], .45)
    model = PureLikelihoodGMM(reg_covar=.025, seed=31).fit(z, labels)
    assert np.all(np.diff(model.means_) < 0)
    assert np.all(model.variances_ >= .025)
    scores = np.linspace(-4, 4, 23)
    density = norm.pdf(scores[:, None], model.means_, np.sqrt(model.variances_))
    expected = density / density.sum(axis=1, keepdims=True)
    model.weights_ = np.array([.99, .009, .001])
    np.testing.assert_allclose(model.compute_pure_likelihood(scores), expected)
    assert np.isfinite(model.compute_pure_likelihood([-1e4, 1e4])).all()
    for i, edge in enumerate(model.compute_optimal_hard_thresholds()):
        density = norm.pdf(edge, model.means_, np.sqrt(model.variances_))
        assert density[i] == pytest.approx(density[i + 1])


def test_pure_evidence_equals_direct_gaussian_bayes_update():
    model = PureLikelihoodGMM()
    model.means_, model.variances_ = np.array([2, 0, -2]), np.array([.5, .8, 1.2])
    prior = np.array([.3, .2, .5])
    direct = prior * norm.pdf(.67, model.means_, np.sqrt(model.variances_))
    virtual = prior * model.compute_pure_likelihood(.67)
    np.testing.assert_allclose(direct / direct.sum(), virtual / virtual.sum())
