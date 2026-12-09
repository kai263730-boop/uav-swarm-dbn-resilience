import joblib
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score

from experiments.common import config_from_cli, figures, load_data, write_json
from src.evaluation.reverse_diagnosis import diagnose
from src.simulator.uav_swarm_env import SUBSYSTEMS


DIAGNOSTIC_CHECKS = (
    "Inspect link SNR, packet delivery ratio, and end-to-end delay over the trough window to verify communication degradation.",
    "Inspect recognition FPS, CPU/memory load, and task queue backlog to evaluate computing and sensing capacity margin.",
    "Inspect remaining battery, surviving node ratio, and thermal/voltage telemetry to plan energy and platform recovery.",
)


def evaluate_diagnosis(model, test, tables):
    """Retrospective paired masks at the complete-telemetry Hybrid CLG-DBN trough (Section 4.5)."""
    if tuple(model.pipeline.pc_groups_) != SUBSYSTEMS:
        raise ValueError("Table 7 requires one component per subsystem in the manuscript order")
    complete, masked = [], []
    for index, trajectory in enumerate(test, 1):
        inputs = {"X_raw": trajectory["X_raw"]}
        td, tr = int(trajectory["t_d"]), int(trajectory["t_r"])
        if getattr(model, "clg_readout_", None) is not None:
            curve = model.predict_clg_curve(inputs)
        elif hasattr(model, "activity_weights_"):
            curve = model.filter_activity_trajectory(inputs) @ model.activity_weights_
        else:
            curve = model.filter_trajectory(inputs) @ model.utility_
        ts = td + int(np.argmin(curve[td:tr + 1]))
        probs = model.diagnose(inputs, ts, use_monitoring_evidence=True)
        labels = trajectory["regime_labels"][ts]
        failed = np.flatnonzero(labels == 2)
        common = {"paper_id": f"T-{index:03d}", "scenario": str(trajectory["scenario"]),
                  "t_star": ts, "gt_comm": labels[0], "gt_comp": labels[1], "gt_energy": labels[2]}
        complete.append({**common, "n_gt_s2": len(failed), "p_comm": probs[0], "p_comp": probs[1],
                         "p_energy": probs[2], "top_subsystem": SUBSYSTEMS[probs.argmax()],
                         "top1_hit": int(labels[probs.argmax()] == 2),
                         "exact_match": int(np.array_equal(probs >= .50, labels == 2))})
        if len(failed) != 1:
            continue
        # Labels define experimental arms only. The control may be S0 or S1.
        fault = int(failed[0])
        control = int(np.flatnonzero(labels != 2)[0])
        row = {**common, "mode": "window", "t_d": td, "failed_subsystem": SUBSYSTEMS[fault],
               "control_subsystem": SUBSYSTEMS[control], "other_has_s1": int(np.any(labels == 1))}
        for arm, target in (("pos", fault), ("neg", control)):
            for direction, condition in (("fwd", False), ("inv", True)):
                posterior = model.diagnose(
                    inputs, ts, use_monitoring_evidence=True, masked_subsystems=(target,),
                    mask_start=td, condition_on_failure=condition, return_full_posterior=True,
                )
                row[f"{arm}_{direction}_s2"] = posterior[target, 2]
                row[f"{arm}_{direction}_abn"] = 1.0 - posterior[target, 0]
                if condition:
                    field = "pos_inv_top1" if arm == "pos" else "ctrl_top1_true_fail"
                    row[field] = int(posterior[:, 2].argmax() == fault)
        masked.append(row)
    pd.DataFrame(complete).to_csv(tables / "diagnosis_by_trajectory.csv", index=False)
    if not masked:
        raise ValueError("No single-fault trajectories available for paired masks")
    pairs = pd.DataFrame(masked)
    pairs.to_csv(tables / "diagnosis_missing_telemetry_by_traj.csv", index=False)
    n = len(pairs)
    truth = np.repeat([1, 0], n)
    row = {"mode": "window", "metric": "failure_S2", "n_pos": n, "n_neg": n}
    for direction in ("fwd", "inv"):
        pos, neg = pairs[f"pos_{direction}_s2"], pairs[f"neg_{direction}_s2"]
        row[f"roc_auc_{direction}"] = roc_auc_score(truth, np.r_[pos, neg])
        row[f"{direction}_recall_050_pct"] = 100 * (pos >= .50).mean()
        row[f"{direction}_fp_050"] = int((neg >= .50).sum())
    delta = pairs["pos_inv_s2"] - pairs["pos_fwd_s2"]
    row["wilcoxon_p"] = wilcoxon(delta, alternative="greater").pvalue if delta.ne(0).any() else 1.0
    pd.DataFrame([row]).to_csv(tables / "diagnosis_missing_telemetry_summary.csv", index=False)


def run(config, models=None):
    paths, train, test = load_data(config)
    if models is None:
        models = joblib.load(paths["checkpoints"] / "models.joblib")
    model = models["pca_gmm"]
    expected = tuple(sorted(str(record["traj_id"]) for record in train))
    if model.pipeline.train_ids_ != expected or any(
        model.pipeline.config[section] != config[section] for section in ("simulation", "features", "dbn")
    ):
        raise ValueError("Diagnostic model checkpoint differs from the current configuration; run stage 03")
    trajectory = test[0]
    use_monitoring = config["diagnosis"]["use_monitoring_evidence"]
    if use_monitoring:
        evaluate_diagnosis(model, test, paths["tables"])
    time, pcs, sensors = diagnose(model, trajectory, use_monitoring)
    pcs.to_csv(paths["tables"] / "diagnosis_pc_failure.csv", index=False)
    sensors.to_csv(paths["tables"] / "diagnosis_sensor_ranking.csv", index=False)
    subsystem_order = dict.fromkeys(model.pipeline.pc_groups_[i]
                                    for i in pcs["failure_probability"].sort_values(ascending=False).index)
    subsystem_checks = dict(zip(("communication", "computing", "energy"), DIAGNOSTIC_CHECKS))
    write_json(paths["tables"] / "diagnosis_context.json", {
        "traj_id": str(trajectory["traj_id"]), "scenario": str(trajectory["scenario"]),
        "time": time, "condition": "C=S2 + monitoring evidence" if use_monitoring else "C=S2",
        "checks_by_subsystem": [{"subsystem": name, "check": subsystem_checks[name]}
                                for name in subsystem_order],
    })
    figures(config, paths).diagnosis(time, pcs, sensors)
    print(f"Diagnosis: {trajectory['traj_id']} at t={time}, {len(sensors)} ranked indicators")


if __name__ == "__main__":
    run(config_from_cli())
