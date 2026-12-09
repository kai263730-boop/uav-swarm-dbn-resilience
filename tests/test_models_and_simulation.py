from copy import deepcopy

import numpy as np
import pytest

from src.evaluation.metrics import resilience
from src.models.pca_dbn_gmm import PCADBNGMM
from src.models.pca_dbn_hard import PCADBNHard
from src.models.raw_dbn_full import RawDBNFull
from src.models.raw_dbn_noisymax import RawDBNNoisyMax
from src.preprocessing.pipeline import FeaturePipeline
from src.simulator.dataset_generator import iter_split


@pytest.mark.parametrize("width", [4, 5])
def test_simulator_labels_and_grouped_pca(config, width):
    config = deepcopy(config)
    config["simulation"]["group_size"] = width
    train = list(iter_split(config, "train"))
    pipeline = FeaturePipeline(config).fit(train)
    assert train[0]["X_raw"].shape[1] == width * 3
    assert len(pipeline.pc_names_) == 3
    for group, metadata in pipeline.pca.diagnostics_.items():
        assert metadata["cumulative_variance"][0] >= .85
        assert metadata["eigenvalues"][0] > 1
        anchor = next(item["anchor"] for item in pipeline.pca.groups if item["id"] == group)
        assert pipeline.pca.components_[group][0, metadata["indices"].index(anchor)] > 0
    assert all(traj["t_0"] < traj["t_d"] < traj["t_r"] and np.all((traj["F_true"] >= 0) &
               (traj["F_true"] <= 1)) for traj in train)


def test_exact_two_slice_backends_and_guard(config, records):
    config = deepcopy(config)
    train, test = records
    pipeline = FeaturePipeline(config).fit(train)
    journey = {"X_raw": test[0]["X_raw"][:3]}
    models = [kind(pipeline, config).fit(train) for kind in (RawDBNFull, RawDBNNoisyMax, PCADBNHard, PCADBNGMM)]
    assert [model.count_free_parameters() for model in models] == [947064, 376, 408, 408]
    expected = [model.filter_trajectory(journey) for model in models]
    assert all(np.allclose(post.sum(axis=1), 1) for post in expected)
    expected_failure = models[-1].diagnose(journey, 2, use_monitoring_evidence=True)
    config["dbn"]["backend"] = "pyagrum"
    for model, posterior in zip(models, expected):
        np.testing.assert_allclose(model.filter_trajectory(journey), posterior, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(models[-1].diagnose(journey, 2, True), expected_failure)
    config["dbn"]["max_clique_states"] = 1
    result = models[0].filter_trajectory(journey)
    assert models[0].last_filter_method_ == "likelihood_weighting"
    assert models[0].last_filter_warning_
    np.testing.assert_allclose(result, expected[0], atol=.02)


def test_resilience_trapezoid_includes_recovery_endpoint():
    assert resilience(np.array([.8, .4, .4, .8]), 1, 3, 0) == pytest.approx(.625)
