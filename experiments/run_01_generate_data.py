import argparse

from src.config import ROOT, project_paths, read_yaml
from src.simulator.dataset_generator import iter_split, save_manifest, save_split


def run(config):
    paths = project_paths(config)
    for split in ("train", "test"):
        trajectories = list(iter_split(config, split))
        save_split(paths["raw"] / f"{split}.npz", trajectories)
        print(f"{split}: {len(trajectories)} trajectories")
    save_manifest(paths["raw"] / "manifest.json", config)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=ROOT / "configs/default_config.yaml")
    run(read_yaml(parser.parse_args().config))
