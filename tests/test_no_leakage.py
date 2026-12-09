from unittest.mock import patch

import numpy as np
import pytest

from src.evaluation.metrics import calibrate_utility
from src.models.pca_dbn_gmm import PCADBNGMM
from src.preprocessing.pipeline import FeaturePipeline


def test_test_paths_cannot_fit_and_do_not_read_labels(config, records):
    train, test = records
    assert not {t["traj_id"] for t in train}.intersection(t["traj_id"] for t in test)
    pipeline = FeaturePipeline(config).fit(train)
    model = PCADBNGMM(pipeline, config).fit(train)
    with pytest.raises(ValueError, match="training"):
        FeaturePipeline(config).fit(test)
    with pytest.raises(ValueError, match="training"):
        model.fit(test)
    with pytest.raises(ValueError, match="training"):
        calibrate_utility(test)
    prior = [scaler.mean_.copy() for scaler in pipeline.pca.scalers_.values()]
    with patch.object(FeaturePipeline, "fit", side_effect=AssertionError("unexpected fit")):
        reference = model.filter_trajectory(test[0])
        features_only = {"X_raw": test[0]["X_raw"]}
        np.testing.assert_array_equal(model.filter_trajectory(features_only), reference)
    for before, scaler in zip(prior, pipeline.pca.scalers_.values()):
        np.testing.assert_array_equal(before, scaler.mean_)


def test_training_utility_and_default(records):
    train, _ = records
    w = calibrate_utility(train)
    truth = np.concatenate([t["F_true"] for t in train])
    labels = np.concatenate([t["C_labels"] for t in train])
    np.testing.assert_allclose(w, [truth[labels == state].mean() for state in range(3)])
    stripped = [{key: item for key, item in traj.items() if key != "F_true"} for traj in train]
    np.testing.assert_array_equal(calibrate_utility(stripped), [1, .5, 0])
