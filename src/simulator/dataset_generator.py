import json
from pathlib import Path

import numpy as np

from src.simulator.disturbance import SCENARIOS
from src.simulator.uav_swarm_env import simulate


def dataset_parameters(config):
    return {"seed": config["seed"], "simulation": config["simulation"]}


def save_manifest(path, config):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(dataset_parameters(config), indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def validate_manifest(path, config):
    if not path.is_file() or json.loads(path.read_text(encoding="utf-8")) != dataset_parameters(config):
        raise ValueError("Dataset configuration does not match the archives; run stage 01")


def iter_split(config, split):
    if split not in ("train", "test"):
        raise ValueError("split must be train or test")
    settings = config["simulation"]
    split_code = 0 if split == "train" else 1
    sequence = np.random.SeedSequence([config["seed"], split_code])
    for index, seed in enumerate(sequence.spawn(settings[f"{split}_count"])):
        trajectory = simulate(seed, SCENARIOS[index % len(SCENARIOS)], settings["horizon"],
                              settings["regions"], settings["upper_thresholds"], settings["group_size"],
                              settings.get("regime_thresholds", (0.74, 0.40)))
        trajectory.update(traj_id=f"{split}-{config['seed']}-{index:05d}", split=split)
        yield trajectory


def save_split(path, trajectories):
    columns = {key: np.stack([traj[key] for traj in trajectories]) for key in trajectories[0]}
    path = Path(path)
    with path.with_suffix(".tmp").open("wb") as stream:
        np.savez_compressed(stream, **columns)
    path.with_suffix(".tmp").replace(path)


def load_split(path, split):
    with np.load(path, allow_pickle=False) as archive:
        columns = {name: archive[name] for name in archive.files}
    records = [{key: values[index] for key, values in columns.items()}
               for index in range(len(columns["traj_id"]))]
    if not records or any(record["split"] != split for record in records):
        raise ValueError(f"Invalid {split} trajectory archive: {path}")
    return records
