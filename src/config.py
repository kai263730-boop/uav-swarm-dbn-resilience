from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]


def read_yaml(path):
    with Path(path).open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def project_paths(config):
    paths = {key: ROOT / value for key, value in config["paths"].items()}
    for folder in paths.values():
        folder.mkdir(parents=True, exist_ok=True)
    for name in ("logs", "checkpoints", "figures", "tables"):
        paths[name] = paths["outputs"] / name
        paths[name].mkdir(parents=True, exist_ok=True)
    return paths
