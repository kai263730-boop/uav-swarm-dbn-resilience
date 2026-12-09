from copy import deepcopy

import numpy as np
import pytest

from src.models.pca_dbn_gmm import PCADBNGMM
from src.preprocessing.pipeline import FeaturePipeline


def test_missing_telemetry_diagnosis_matches_pyagrum_and_backward_compat(config, records):
    config = deepcopy(config)
    train, test = records
    pipeline = FeaturePipeline(config).fit(train)
    model = PCADBNGMM(pipeline, config).fit(train)
    traj = {"X_raw": test[0]["X_raw"][:5]}

    # Backward compatibility: original 3-argument call returns (K_pc,) S2 probabilities
    legacy = model.diagnose(traj, 4, use_monitoring_evidence=True)
    full_post = model.diagnose(traj, 4, use_monitoring_evidence=True, return_full_posterior=True)
    assert legacy.shape == (len(model.pi_Z),)
    assert full_post.shape == (len(model.pi_Z), 3)
    np.testing.assert_allclose(full_post.sum(axis=1), 1.0, atol=1e-12)
    np.testing.assert_allclose(full_post[:, 2], legacy, atol=1e-12)

    # Index selector and subsystem name selector must match identically
    masked_by_idx_inv = model.diagnose(
        traj, 4, use_monitoring_evidence=True,
        masked_subsystems=(0,), mask_start=1, condition_on_failure=True, return_full_posterior=True,
    )
    masked_by_name_inv = model.diagnose(
        traj, 4, use_monitoring_evidence=True,
        masked_subsystems=("communication",), mask_start=1, condition_on_failure=True, return_full_posterior=True,
    )
    masked_fwd = model.diagnose(
        traj, 4, use_monitoring_evidence=True,
        masked_subsystems=("communication",), mask_start=1, condition_on_failure=False, return_full_posterior=True,
    )
    np.testing.assert_allclose(masked_by_idx_inv, masked_by_name_inv, atol=1e-12)
    np.testing.assert_allclose(masked_fwd.sum(axis=1), 1.0, atol=1e-12)
    np.testing.assert_allclose(masked_by_idx_inv.sum(axis=1), 1.0, atol=1e-12)

    # Exact cross-check against pyAgrum junction-tree backend for both forward and inverse masked queries
    config["dbn"]["backend"] = "pyagrum"
    pyagrum_inv = model.diagnose(
        traj, 4, use_monitoring_evidence=True,
        masked_subsystems=("communication",), mask_start=1, condition_on_failure=True, return_full_posterior=True,
    )
    pyagrum_fwd = model.diagnose(
        traj, 4, use_monitoring_evidence=True,
        masked_subsystems=("communication",), mask_start=1, condition_on_failure=False, return_full_posterior=True,
    )
    np.testing.assert_allclose(pyagrum_inv, masked_by_idx_inv, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(pyagrum_fwd, masked_fwd, rtol=1e-10, atol=1e-12)


def test_missing_telemetry_validation_errors(config, records):
    config = deepcopy(config)
    train, test = records
    pipeline = FeaturePipeline(config).fit(train)
    model = PCADBNGMM(pipeline, config).fit(train)
    traj = {"X_raw": test[0]["X_raw"][:4]}

    with pytest.raises(ValueError, match="Unknown subsystem name"):
        model.diagnose(traj, 3, use_monitoring_evidence=True, masked_subsystems=("unknown_sub",))
    with pytest.raises(ValueError, match="out of range"):
        model.diagnose(traj, 3, use_monitoring_evidence=True, masked_subsystems=(99,))
    with pytest.raises(ValueError, match="mask_start"):
        model.diagnose(traj, 2, use_monitoring_evidence=True, masked_subsystems=(0,), mask_start=3)
