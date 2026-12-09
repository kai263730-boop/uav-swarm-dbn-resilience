import numpy as np

from src.models.hybrid_clg_readout import SubsystemKalman1D, SwitchingCLGReadout


def test_kalman_1d_strict_causality():
    rng = np.random.default_rng(7)
    train_series = [np.cumsum(rng.normal(0, 0.1, size=60)) for _ in range(10)]
    kf = SubsystemKalman1D().fit(train_series)
    test_seq = np.cumsum(rng.normal(0, 0.1, size=50))
    full = kf.filter(test_seq)
    prefix = kf.filter(test_seq[:20])
    np.testing.assert_allclose(prefix, full[:20], atol=1e-12)


def test_switching_clg_readout_causality_and_range():
    rng = np.random.default_rng(11)
    tr_pcs = [rng.normal(size=(40, 3)) for _ in range(8)]
    tr_post = [np.full((40, 27), 1.0 / 27.0) for _ in range(8)]
    tr_f = [rng.uniform(0.2, 0.9, size=40) for _ in range(8)]
    ro = SwitchingCLGReadout(ridge=50.0).fit(tr_pcs, tr_post, tr_f)
    assert ro.count_free_parameters() == 3 * 3 + 27 * 4

    te_pc = rng.normal(size=(35, 3))
    te_post = np.full((35, 27), 1.0 / 27.0)
    full = ro.predict(te_pc, te_post)
    prefix = ro.predict(te_pc[:15], te_post[:15])
    assert np.all((full >= 0.0) & (full <= 1.0))
    np.testing.assert_allclose(prefix, full[:15], atol=1e-12)
