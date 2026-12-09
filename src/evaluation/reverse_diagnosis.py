import numpy as np
import pandas as pd

from src.simulator.uav_swarm_env import FEATURES, FEATURES_ZH


def diagnose(model, trajectory, use_monitoring_evidence=False):
    start, end = int(trajectory["t_d"]), int(trajectory["t_r"])
    if getattr(model, "clg_readout_", None) is not None:
        predicted = model.predict_clg_curve(trajectory)
    elif hasattr(model, "activity_weights_"):
        predicted = model.filter_activity_trajectory(trajectory) @ model.activity_weights_
    else:
        predicted = model.filter_trajectory(trajectory) @ model.utility_
    time = start + int(np.argmin(predicted[start:end + 1]))
    failure = model.diagnose(trajectory, time, use_monitoring_evidence)
    pipeline = model.pipeline
    scores = dict.fromkeys(pipeline.pca.indices, 0.0)
    for (group, component), probability in zip(pipeline.pc_members_, failure):
        weights = abs(pipeline.pca.components_[group][component])
        for index, share in zip(pipeline.pca.diagnostics_[group]["indices"], weights / weights.sum()):
            scores[index] += float(probability * share)
    sensors = pd.DataFrame(
        [(FEATURES[index], FEATURES_ZH[index], score) for index, score in scores.items()],
        columns=["indicator", "indicator_zh", "contribution"],
    ).sort_values("contribution", ascending=False, kind="stable").reset_index(drop=True)
    pcs = pd.DataFrame({"component": pipeline.pc_names_, "failure_probability": failure})
    return time, pcs, sensors
