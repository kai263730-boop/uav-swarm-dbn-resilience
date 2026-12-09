from experiments import (run_01_generate_data, run_02_eda_and_pca, run_03_main_comparison,
                         run_04_small_sample, run_05_diagnosis)
from experiments.common import parser
from src.config import ROOT, read_yaml


def main():
    arguments = parser()
    arguments.add_argument("--sensitivity", default=ROOT / "configs/sensitivity_config.yaml")
    options = arguments.parse_args()
    config = read_yaml(options.config)
    run_01_generate_data.run(config)
    pipeline = run_02_eda_and_pca.run(config)
    models = run_03_main_comparison.run(config, pipeline)
    run_05_diagnosis.run(config, models)
    run_04_small_sample.run(config, read_yaml(options.sensitivity))


if __name__ == "__main__":
    main()
