import numpy as np
from threadpoolctl import threadpool_limits

from src.preprocessing.gmm_likelihood import PureLikelihoodGMM
from src.preprocessing.grouped_pca import GroupedPCA, log_transform
from src.simulator.uav_swarm_env import ACTIVITY_SUBSYSTEMS, HEALTH_DIRECTIONS, SUBSYSTEMS, three_states


def require_training(trajectories):
    if not trajectories or any(traj.get("split") != "train" for traj in trajectories):
        raise ValueError("fit accepts training trajectories only")
    ids = [str(traj["traj_id"]) for traj in trajectories]
    if len(set(ids)) != len(ids):
        raise ValueError("Training trajectory IDs must be unique")
    return tuple(sorted(ids))


class FeaturePipeline:
    def __init__(self, config):
        self.config = config

    @threadpool_limits.wrap(limits=1)
    def fit(self, train_data):
        self.train_ids_ = require_training(train_data)
        feature = self.config["features"]
        size = self.config["simulation"]["group_size"]
        raw = np.concatenate([traj["X_raw"] for traj in train_data])
        regimes = np.concatenate([traj["regime_labels"] for traj in train_data])
        self.pca = GroupedPCA(feature["groups"], size, feature["variance_target"]).fit(raw)
        projected = self.pca.transform(raw)
        self.gmms_, self.pc_groups_, self.pc_names_, self.pc_members_ = [], [], [], []
        for group in self.pca.groups:
            name, subsystem = group["id"], group["subsystem"]
            for component, scores in enumerate(projected[name].T):
                seed = (self.config["seed"] + len(self.gmms_)) % (2 ** 32)
                gmm = PureLikelihoodGMM(reg_covar=feature["reg_covar"],
                                        max_per_state=feature["balanced_max_per_state"], seed=seed)
                self.gmms_.append(gmm.fit(scores, regimes[:, SUBSYSTEMS.index(subsystem)]))
                self.pc_names_.append(f"{name}_PC{component + 1}")
                self.pc_groups_.append(subsystem)
                self.pc_members_.append((name, component))
        self.pc_thresholds_ = np.array([gmm.compute_optimal_hard_thresholds() for gmm in self.gmms_])
        aligned = log_transform(raw, self.pca.indices) * HEALTH_DIRECTIONS[self.pca.indices]
        centers = []
        for column, group_index in enumerate(self.raw_groups_):
            centers.append([np.median(aligned[regimes[:, group_index] == state, column])
                            for state in range(3)])
        centers = np.asarray(centers)
        if np.any(np.diff(centers, axis=-1) >= 0):
            raise ValueError("Raw indicator medians do not follow their configured health directions")
        self.raw_thresholds_ = (centers[:, :-1] + centers[:, 1:]) / 2
        return self

    @property
    def raw_groups_(self):
        return [index // 5 for index in self.pca.indices]

    def parents(self, raw=False):
        groups = [SUBSYSTEMS[index] for index in self.raw_groups_] if raw else self.pc_groups_
        return [tuple(index for index, name in enumerate(groups) if name in expected)
                for expected in ACTIVITY_SUBSYSTEMS]

    def transform(self, trajectory):
        X = trajectory["X_raw"]
        pcs = np.concatenate(list(self.pca.transform(X).values()), axis=1)
        likelihoods = np.stack([gmm.compute_pure_likelihood(pcs[:, index])
                                for index, gmm in enumerate(self.gmms_)], axis=1)
        aligned = log_transform(X, self.pca.indices) * HEALTH_DIRECTIONS[self.pca.indices]
        return {
            "pcs": pcs, "likelihoods": likelihoods,
            "pc_states": three_states(pcs, self.pc_thresholds_.T),
            "raw_states": three_states(aligned, self.raw_thresholds_.T),
        }
