from dataclasses import dataclass

import numpy as np


SCENARIOS = ("link_interference", "node_loss", "rerouting_recovery")


@dataclass(frozen=True)
class Disturbance:
    name: str
    start: int
    recovery: int
    stress: np.ndarray


def disruption_profile(position, scenario, primary):
    recovery = np.minimum((1 - position) / 0.36, 1)
    if not primary or scenario == "link_interference":
        return np.minimum(position / 0.24, 1) * recovery
    if scenario == "node_loss":
        return np.where(position > 0, recovery, 0)
    onset = np.minimum(position / 0.16, 1)
    staged_repair = np.interp(position, [0, 0.35, 0.61, 0.80, 1], [1, 1, 0.65, 0.65, 0])
    return onset * staged_repair


def draw_disturbance(rng, horizon, scenario):
    """Draw independently timed, dimensionless service disruptions."""
    group_order = {"link_interference": (0, 1, 2), "node_loss": (2, 1, 0),
                   "rerouting_recovery": (0, 2, 1)}[scenario]
    stress = np.zeros((horizon, 3))
    starts, ends = [], []
    for rank, group in enumerate(group_order):
        start = int(rng.integers(5, horizon - 12))
        duration = int(rng.integers(8, min(24, horizon - start - 1) + 1))
        if rank and rng.random() < 0.18:
            continue
        end = start + duration
        depth = rng.uniform(0.67, 0.93) if rank == 0 or rng.random() < 0.68 else rng.uniform(0.30, 0.46)
        position = np.linspace(0, 1, duration + 1)
        profile = disruption_profile(position, scenario, rank == 0)
        stress[start:end + 1, group] = depth * profile
        starts.append(start)
        ends.append(end)
    return Disturbance(scenario, min(starts), max(ends), stress)
