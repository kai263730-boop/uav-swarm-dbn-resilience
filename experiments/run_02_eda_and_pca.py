import joblib
import numpy as np

from experiments.common import config_from_cli, figures, load_data, write_json
from src.preprocessing.pipeline import FeaturePipeline


def run(config):
    paths, train, _ = load_data(config)
    pipeline = FeaturePipeline(config).fit(train)
    joblib.dump(pipeline, paths["processed"] / "features.joblib")
    raw = np.concatenate([trajectory["X_raw"] for trajectory in train])
    pcs = np.concatenate(list(pipeline.pca.transform(raw).values()), axis=1)
    correlation = np.corrcoef(raw, rowvar=False)
    groups = np.asarray(pipeline.raw_groups_)
    upper = np.triu_indices_from(correlation, k=1)
    absolute = abs(correlation[upper])
    same = groups[upper[0]] == groups[upper[1]]
    np.savetxt(paths["tables"] / "raw_correlations.csv", correlation, delimiter=",")
    write_json(paths["tables"] / "feature_diagnostics.json", {
        "training_trajectories": len(train),
        "raw_correlation": {"within_abs_min": float(absolute[same].min()),
                            "within_abs_max": float(absolute[same].max()),
                            "between_abs_max": float(absolute[~same].max())},
        "pca": pipeline.pca.diagnostics_,
        "gmm": [{"pc": name, "means": gmm.means_.tolist(), "variances": gmm.variances_.tolist(),
                 "weights": gmm.weights_.tolist(), "thresholds": bounds.tolist(),
                 "converged": gmm.converged_}
                for name, gmm, bounds in zip(pipeline.pc_names_, pipeline.gmms_, pipeline.pc_thresholds_)],
    })
    chart = figures(config, paths)
    chart.correlation(raw, pipeline)
    chart.pca(pipeline)
    chart.gmm(pcs, pipeline)
    print(f"EDA: {len(pipeline.gmms_)} retained principal components")
    return pipeline


if __name__ == "__main__":
    run(config_from_cli())
