import logging
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from threadpoolctl import threadpool_limits

from experiments.common import config_from_cli, figures, load_data, write_json
from src.evaluation.metrics import calibrate_activity_readout, calibrate_utility, evaluate_curve, performance
from src.models.pca_dbn_gmm import PCADBNGMM
from src.models.pca_dbn_hard import PCADBNHard
from src.models.raw_dbn_full import RawDBNFull
from src.models.raw_dbn_noisymax import RawDBNNoisyMax
from src.models.rnn_baselines import LSTMDirectRegressor
from src.preprocessing.pipeline import FeaturePipeline
from src.visualization.figures import MODELS


GRAPHICAL_BASELINES = {"raw_full": RawDBNFull, "raw_noisymax": RawDBNNoisyMax, "pca_hard": PCADBNHard}


def fit_models(config, train, pipeline=None, *, include=MODELS):
    pipeline = pipeline if pipeline is not None else FeaturePipeline(config).fit(train)
    utility = calibrate_utility(train)
    models, durations = {}, {}
    for key in include:
        started = perf_counter()
        if key == "lstm":
            model = LSTMDirectRegressor(seed=int(config["seed"])).fit(train)
        elif key == "pca_gmm":
            model = PCADBNGMM(pipeline, config).fit(train)
            model.activity_weights_ = calibrate_activity_readout(train, prior_strength=5.0)
            model.utility_ = utility
            model.fit_clg_readout(train, ridge=50.0)
        else:
            model = GRAPHICAL_BASELINES[key](pipeline, config).fit(train)
            model.utility_ = utility
        durations[key] = perf_counter() - started
        models[key] = model
    return models, durations


def assess(models, test):
    training_ids = set().union(*(model.train_ids_ if key == "lstm" else model.pipeline.train_ids_
                                 for key, model in models.items()))
    test_ids = [str(record["traj_id"]) for record in test]
    if (len(set(test_ids)) != len(test_ids) or any(record["split"] != "test" for record in test)
            or training_ids.intersection(test_ids)):
        raise ValueError("Evaluation requires disjoint test trajectories")
    rows, all_curves = [], {}
    for index, record in enumerate(test, 1):
        curves = {}
        inputs = {"X_raw": record["X_raw"]}
        for key, model in models.items():
            if key == "lstm":
                curve = model.predict_curve(inputs)
                method, warning = "direct_regression", ""
            elif key == "pca_gmm":
                curve = model.predict_clg_curve(inputs)
                method, warning = "exact_tensor", ""
            else:
                curve = performance(model.filter_trajectory(inputs), model.utility_)
                method, warning = model.last_filter_method_, model.last_filter_warning_
            rows.append({
                "paper_id": f"T-{index:03d}",
                "traj_id": str(record["traj_id"]), "scenario": str(record["scenario"]), "model": key,
                **evaluate_curve(curve, record), "step_latency_ms": float(np.mean(model.step_latency_ms_)),
                "filter_method": method, "filter_warning": warning,
            })
            curves[key] = curve
        all_curves[str(record["traj_id"])] = curves
    return pd.DataFrame(rows), all_curves


def paired_comparisons(results):
    rows = []
    for metric in ("rmse", "mae", "r_abs_error"):
        values = results.pivot(index="traj_id", columns="model", values=metric)
        if values.isna().any().any():
            raise ValueError("Incomplete trajectory pairs")
        for baseline in GRAPHICAL_BASELINES:
            diff = values["pca_gmm"] - values[baseline]
            p = wilcoxon(diff, alternative="two-sided").pvalue if diff.ne(0).any() else 1.0
            rows.append({"baseline": baseline, "metric": metric, "p_value": p,
                         "mean_difference": diff.mean(), "n_pairs": len(diff)})
    return pd.DataFrame(rows)


def compression_summary(models):
    raw, pca = models["raw_full"], models["pca_gmm"]
    result = []
    for i, (raw_parents, pca_parents) in enumerate(zip(raw.parents, pca.parents)):
        raw0, pca0 = 2 * 3 ** len(raw_parents), 2 * 3 ** len(pca_parents)
        result.append({"activity": f"A{i+1}", "raw_parents": len(raw_parents),
                       "pca_parents": len(pca_parents), "raw_initial": raw0, "pca_initial": pca0,
                       "raw_transition": 3 * raw0, "pca_transition": 3 * pca0,
                       "compression": 1 - pca0 / raw0})
    return result


@threadpool_limits.wrap(limits=1)
def run(config, pipeline=None):
    paths, train, test = load_data(config)
    models, durations = fit_models(config, train, pipeline)
    logging.basicConfig(filename=paths["logs"] / "run_03_inference.log", encoding="utf-8", level=logging.INFO)
    results, curves = assess(models, test)
    results.to_csv(paths["tables"] / "comparison_by_trajectory.csv", index=False)
    paired_comparisons(results).to_csv(paths["tables"] / "comparison_wilcoxon.csv", index=False)
    summary = results.groupby("model")[["rmse", "mae", "r", "r_true", "r_abs_error", "step_latency_ms"]].mean()
    summary["free_parameters"] = pd.Series({key: model.count_free_parameters() for key, model in models.items()})
    summary["rmse_sd"] = results.groupby("model")["rmse"].std()
    summary["r_signed_bias"] = summary["r"] - summary["r_true"]
    summary["fit_seconds"] = pd.Series(durations)
    summary = summary.reindex(MODELS)
    summary.to_csv(paths["tables"] / "comparison_summary.csv")
    pd.DataFrame(compression_summary(models)).to_csv(paths["tables"] / "activity_cpt_compression.csv", index=False)
    all_curves = pd.concat([
        pd.DataFrame({"paper_id": f"T-{index:03d}", "traj_id": str(record["traj_id"]),
                      "scenario": record["scenario"], "t": np.arange(len(record["F_true"])),
                      "t_d": record["t_d"], "t_r": record["t_r"],
                      "f_true": record["F_true"], **curves[str(record["traj_id"])]})
        for index, record in enumerate(test, 1)
    ], ignore_index=True)
    all_curves.to_csv(paths["tables"] / "performance_curves.csv", index=False)
    phase_rows = []
    for key in MODELS:
        error = all_curves[key] - all_curves["f_true"]
        row = {"model": key}
        for phase, mask in (("trough", all_curves["f_true"] < .50), ("steady", all_curves["f_true"] >= .50)):
            row[phase + "_rmse"] = np.sqrt((error[mask] ** 2).mean())
            row[phase + "_bias"] = error[mask].mean()
        phase_rows.append(row)
    pd.DataFrame(phase_rows).to_csv(paths["tables"] / "phase_bias.csv", index=False)
    results.groupby(["scenario", "model"])[["rmse", "r_abs_error"]].mean().to_csv(
        paths["tables"] / "comparison_by_scenario.csv")
    # Clean readout progression ablation: 3-state vs 27-state discrete vs 27-switch Hybrid CLG-DBN
    ablation_rows = []
    activity_weights = models["pca_gmm"].activity_weights_
    for key in ("pca_hard", "pca_gmm"):
        m = models[key]
        modes = [("capability_3state", "3st"), ("activity_27state", "27st")]
        if key == "pca_gmm":
            modes.append(("hybrid_clg_27switch", "clg27"))
        for readout_name, mode in modes:
            evs = []
            for rec in test:
                inp = {"X_raw": rec["X_raw"]}
                if mode == "clg27":
                    c = m.predict_clg_curve(inp)
                elif mode == "27st":
                    c = performance(m.filter_activity_trajectory(inp), activity_weights)
                else:
                    c = performance(m.filter_trajectory(inp), m.utility_)
                evs.append(evaluate_curve(c, rec))
            df_ev = pd.DataFrame(evs)
            ablation_rows.append({
                "model": key, "readout": readout_name,
                "rmse": float(df_ev["rmse"].mean()), "rmse_sd": float(df_ev["rmse"].std()),
                "mae": float(df_ev["mae"].mean()), "r_abs_error": float(df_ev["r_abs_error"].mean()),
                "r_signed_bias": float((df_ev["r"] - df_ev["r_true"]).mean()),
            })
    pd.DataFrame(ablation_rows).to_csv(paths["tables"] / "readout_ablation.csv", index=False)
    model = models["pca_gmm"]
    write_json(paths["logs"] / "main_run.json", {
        "configuration": config, "training_ids": list(model.pipeline.train_ids_),
        "test_ids": [str(trajectory["traj_id"]) for trajectory in test],
        "utility": model.utility_.tolist(), "activity_cpt": compression_summary(models),
        "activity_weights": model.activity_weights_.tolist(),
        "inference_profiles": {key: item.inference_profile() for key, item in models.items() if key != "lstm"},
        "em_log_likelihood": model.em_.ll_history, "em_penalized_objective": model.em_.objective_history,
        "noisy_max_mle": [{"success": bool(gate.result_.success), "status": str(gate.result_.message),
                           "negative_log_likelihood": float(gate.result_.fun)}
                          for gate in [*models["raw_noisymax"].noisy_initial,
                                       *models["raw_noisymax"].noisy_transition,
                                       *models["raw_noisymax"].noisy_capability]],
    })
    write_json(paths["checkpoints"] / "utility.json", {"weights": model.utility_.tolist(),
                                                       "activity_weights": model.activity_weights_.tolist()})
    joblib.dump(models, paths["checkpoints"] / "models.joblib", compress=3)
    example = test[0]
    figures(config, paths).comparison(example, curves[str(example["traj_id"])])
    print(summary.to_string())
    return models


if __name__ == "__main__":
    run(config_from_cli())
