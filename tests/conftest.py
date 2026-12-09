from copy import deepcopy

import pytest

from src.config import ROOT, read_yaml
from src.simulator.dataset_generator import iter_split


@pytest.fixture(scope="session")
def config():
    value = deepcopy(read_yaml(ROOT / "configs/default_config.yaml"))
    value["simulation"].update(train_count=35, test_count=3, horizon=48)
    value["dbn"]["em_max_iter"] = 6
    return value


@pytest.fixture(scope="session")
def records(config):
    return list(iter_split(config, "train")), list(iter_split(config, "test"))
