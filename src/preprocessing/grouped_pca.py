import warnings

import numpy as np
from factor_analyzer.factor_analyzer import calculate_bartlett_sphericity, calculate_kmo
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from src.simulator.uav_swarm_env import HEALTH_DIRECTIONS


def feature_indices(group_size):
    return [index for index in range(15) if index % 5 < group_size]


def log_transform(X, indices):
    converted = np.array(X, dtype=float, copy=True)
    if 2 in indices:
        delay = indices.index(2)
        if np.any(converted[..., delay] < 0):
            raise ValueError("End-to-end delay must be nonnegative")
        converted[..., delay] = np.log1p(converted[..., delay])
    return converted


class GroupedPCA:
    def __init__(self, groups, group_size=5, variance_target=0.85):
        self.indices = feature_indices(group_size)
        self.groups = groups
        self.variance_target = variance_target
        group_ids = [group["id"] for group in groups]
        selected = [index for group in groups for index in group["indices"] if index in self.indices]
        if len(set(group_ids)) != len(group_ids) or sorted(selected) != self.indices:
            raise ValueError("Physical groups must uniquely partition the active indicators")

    def fit(self, X_train):
        X = log_transform(X_train, self.indices)
        self.scalers_, self.components_, self.diagnostics_ = {}, {}, {}
        for group in self.groups:
            name = group["id"]
            original = [index for index in group["indices"] if index in self.indices]
            columns = [self.indices.index(index) for index in original]
            anchor = original.index(group["anchor"])
            if HEALTH_DIRECTIONS[group["anchor"]] != 1 or len(original) < 2:
                raise ValueError(f"{name}: provide a positive anchor and at least two indicators")
            data = X[:, columns]
            scaler = StandardScaler().fit(data)
            standardized = scaler.transform(data)
            kmo, kmo_total = calculate_kmo(standardized)
            bartlett, p_value = calculate_bartlett_sphericity(standardized)
            pca = PCA(svd_solver="full").fit(standardized)
            eigenvalues = pca.explained_variance_ * (len(data) - 1) / len(data)
            cumulative = np.cumsum(pca.explained_variance_ratio_)
            count = int(np.searchsorted(cumulative, self.variance_target)) + 1
            if count > len(eigenvalues) or np.any(eigenvalues[:count] <= 1):
                raise ValueError(f"{name}: no components meet both PCA criteria; revise the physical grouping")
            components = pca.components_[:count].copy()
            health_directions = HEALTH_DIRECTIONS[original]
            audit = []
            for number, component in enumerate(components):
                if component[anchor] < 0:
                    component *= -1
                oriented = component * health_directions
                bidirectional = bool(np.any(oriented < -1e-8) and np.any(oriented > 1e-8))
                audit.append({"component": number + 1, "loading_signs": np.sign(component).tolist(),
                              "health_aligned_signs": np.sign(oriented).tolist(),
                              "bidirectional": bidirectional})
                if number and bidirectional:
                    warnings.warn(f"{name} PC{number + 1} has opposing health loadings; split into physical subgroups",
                                  RuntimeWarning, stacklevel=2)
            self.scalers_[name] = scaler
            self.components_[name] = components
            self.diagnostics_[name] = {
                "indices": original, "kmo": float(kmo_total), "item_kmo": kmo.tolist(),
                "bartlett_chi2": float(bartlett), "bartlett_p": float(p_value),
                "eigenvalues": eigenvalues.tolist(), "cumulative_variance": cumulative.tolist(),
                "components": count, "loading_audit": audit,
            }
        return self

    def transform(self, X):
        X = log_transform(X, self.indices)
        return {
            name: self.scalers_[name].transform(
                X[:, [self.indices.index(index) for index in self.diagnostics_[name]["indices"]]]
            ) @ components.T
            for name, components in self.components_.items()
        }
