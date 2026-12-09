from copy import deepcopy

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from threadpoolctl import threadpool_limits
from tqdm import tqdm

from experiments.common import figures, load_data, parser, write_json
from experiments.run_03_main_comparison import GRAPHICAL_BASELINES, assess, fit_models
from src.config import ROOT, read_yaml


@threadpool_limits.wrap(limits=1)
def evaluate_repeat(config, train, test, sizes, repeat, seed):
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(train))
    rows, manifest = [], []
    for k in sizes:
        # Table 6 uses nested subsets for the graphical baselines and a shared
        # size-specific draw for the activity readout and direct regression.
        size_seed = int(config["seed"]) + 1000 * repeat + k
        indices = (np.random.default_rng(size_seed).choice(len(train), size=k, replace=False)
                   if k < len(train) else range(len(train)))
        for keys, chosen, run_seed in ((tuple(GRAPHICAL_BASELINES), order[:k], int(seed)),
                                       (("pca_gmm", "lstm"), indices, size_seed)):
            sample = [train[index] for index in chosen]
            local_config = deepcopy(config)
            local_config["seed"] = run_seed
            models, _ = fit_models(local_config, sample, include=keys)
            results, _ = assess(models, test)
            for key, group in results.groupby("model"):
                rows.append({"repeat": repeat, "seed": run_seed, "k": k, "model": key,
                             "rmse": float(group["rmse"].mean()), "mae": float(group["mae"].mean()),
                             "r_abs_error": float(group["r_abs_error"].mean()),
                             "filter_methods": ",".join(sorted(set(group["filter_method"])))})
            manifest.append({"k": k, "seed": run_seed, "repeat": repeat, "models": list(keys),
                             "train_ids": [str(record["traj_id"]) for record in sample]})
    return rows, manifest


def run(config, sensitivity):
    paths, train, test = load_data(config)
    sizes, repeats, jobs = sensitivity["sizes"], sensitivity["repeats"], sensitivity["jobs"]
    if not sizes or min(sizes) < 1 or len(set(sizes)) != len(sizes) or max(sizes) > len(train) or repeats < 2:
        raise ValueError("Use distinct available training sizes and at least two independent repeats")
    seeds = np.random.SeedSequence([config["seed"], 47]).generate_state(repeats)
    with parallel_config(backend="loky", inner_max_num_threads=1):
        runs = Parallel(n_jobs=jobs, return_as="generator")(
            delayed(evaluate_repeat)(config, train, test, sizes, repeat, int(seed))
            for repeat, seed in enumerate(seeds)
        )
        complete = list(tqdm(runs, total=repeats, desc="Sensitivity repeats"))
    rows = pd.DataFrame([row for run_rows, _ in complete for row in run_rows])
    rows.to_csv(paths["tables"] / "sensitivity_repeats.csv", index=False)
    summary = rows.groupby(["k", "model"]).agg(
        mean_rmse=("rmse", "mean"), std_rmse=("rmse", "std"),
        mean_mae=("mae", "mean"), std_mae=("mae", "std"),
        mean_r_abs_error=("r_abs_error", "mean"), std_r_abs_error=("r_abs_error", "std"),
    ).reset_index()
    summary.to_csv(paths["tables"] / "sensitivity_summary.csv", index=False)
    write_json(paths["logs"] / "sensitivity_manifest.json", {
        "test_ids": [str(record["traj_id"]) for record in test],
        "samples": [item for _, manifests in complete for item in manifests],
    })
    figures(config, paths).sensitivity(summary)
    print(f"Sensitivity: {len(rows)} model × size × seed evaluations")


if __name__ == "__main__":
    arguments = parser()
    arguments.add_argument("--sensitivity", default=ROOT / "configs/sensitivity_config.yaml")
    options = arguments.parse_args()
    run(read_yaml(options.config), read_yaml(options.sensitivity))
