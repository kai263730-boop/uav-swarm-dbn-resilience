import numpy as np
import pytest

from src.models.rnn_baselines import LSTMDirectRegressor


def test_direct_lstm_causality_and_range(records):
    train, test = records
    model = LSTMDirectRegressor(max_epochs=3).fit(train)
    assert model.count_free_parameters() == 6305
    raw = test[0]["X_raw"]
    predicted = model.predict_curve({"X_raw": raw})
    assert predicted.shape == (len(raw),)
    assert np.all((predicted >= 0) & (predicted <= 1))
    np.testing.assert_allclose(model.predict_curve({"X_raw": raw[:16]}), predicted[:16], atol=1e-7)


def test_direct_lstm_rejects_test_trajectories(records):
    _, test = records
    with pytest.raises(ValueError, match="training trajectories only"):
        LSTMDirectRegressor().fit(test)
