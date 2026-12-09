import argparse
import json

from src.config import ROOT, project_paths, read_yaml
from src.simulator.dataset_generator import load_split, validate_manifest
from src.visualization.figures import Figures


def parser():
    result = argparse.ArgumentParser()
    result.add_argument("--config", default=ROOT / "configs/default_config.yaml")
    return result


def config_from_cli():
    return read_yaml(parser().parse_args().config)


def load_data(config):
    paths = project_paths(config)
    validate_manifest(paths["raw"] / "manifest.json", config)
    train, test = (load_split(paths["raw"] / f"{split}.npz", split) for split in ("train", "test"))
    for records, split in ((train, "train"), (test, "test")):
        simulation = config["simulation"]
        expected_ids = [f"{split}-{config['seed']}-{i:05d}" for i in range(simulation[f"{split}_count"])]
        if [record["traj_id"] for record in records] != expected_ids or any(
            record["X_raw"].shape != (simulation["horizon"], 3 * simulation["group_size"])
            for record in records
        ):
            raise ValueError(f"{split}.npz does not match this configuration; run stage 01")
    return paths, train, test


def figures(config, paths):
    return Figures(paths["figures"], config["plots"]["language"], config["plots"]["dpi"])


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
