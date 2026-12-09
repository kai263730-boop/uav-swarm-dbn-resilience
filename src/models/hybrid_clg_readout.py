"""Grouped Hybrid Conditional Linear Gaussian (CLG-DBN / SLDS) continuous-discrete readout.

Pairs exact causal 1D Kalman filtering (continuous Gaussian DBN) on each physical subsystem's
grouped principal component with discrete 2TBN regime-posterior-gated switching linear Gaussian
readout. Preserves strict subsystem boundaries, causality, and zero test-set leakage.
"""
import numpy as np

from src.preprocessing.pipeline import require_training


class SubsystemKalman1D:
    """1D Linear Dynamical System (continuous Gaussian DBN) fitted via method-of-moments."""

    def fit(self, train_series_list):
        all_y = np.concatenate(train_series_list)
        self.mu_ = float(all_y.mean())
        y0 = np.concatenate([s[:-2] - self.mu_ for s in train_series_list if len(s) >= 3])
        y1 = np.concatenate([s[1:-1] - self.mu_ for s in train_series_list if len(s) >= 3])
        y2 = np.concatenate([s[2:] - self.mu_ for s in train_series_list if len(s) >= 3])
        c0 = float(np.mean((all_y - self.mu_) ** 2))
        c1 = float(np.mean(y0 * y1)) if len(y0) else 0.0
        c2 = float(np.mean(y0 * y2)) if len(y0) else 0.0
        self.a_ = float(np.clip(c2 / max(c1, 1e-6), 0.70, 0.995))
        var_z = float(np.clip(c1 / self.a_, 0.10 * c0, 0.98 * c0))
        self.r_ = float(max(c0 - var_z, 0.02 * c0))
        self.q_ = float(max(var_z * (1.0 - self.a_ ** 2), 1e-4))
        self.p0_ = var_z
        return self

    def filter(self, y):
        y = np.asarray(y, dtype=float)
        n = len(y)
        x_hat = np.empty(n, dtype=float)
        m, p = self.mu_, self.p0_
        for t in range(n):
            if t > 0:
                m = self.mu_ + self.a_ * (m - self.mu_)
                p = (self.a_ ** 2) * p + self.q_
            k = p / (p + self.r_)
            m = m + k * (y[t] - m)
            p = (1.0 - k) * p
            x_hat[t] = m
        return x_hat

    @staticmethod
    def count_free_parameters():
        # Transition coefficient a_g, process variance q_g, observation variance r_g
        return 3


class SwitchingCLGReadout:
    """Regime-gated conditional linear Gaussian readout (SLDS) with empirical Bayes ridge shrinkage."""

    def __init__(self, ridge=50.0):
        if ridge <= 0:
            raise ValueError("Ridge shrinkage strength must be positive")
        self.ridge = float(ridge)

    def fit(self, train_pc_list, train_post_list, train_f_list, train_data=None):
        if train_data is not None:
            self.train_ids_ = require_training(train_data)
        n_groups = train_pc_list[0].shape[1]
        self.kfs_ = [SubsystemKalman1D().fit([s[:, g] for s in train_pc_list]) for g in range(n_groups)]
        z_hats = [self._filter_matrix(s) for s in train_pc_list]

        Z = np.concatenate(z_hats, axis=0)
        P = np.concatenate(train_post_list, axis=0)
        y = np.concatenate(train_f_list, axis=0)
        N, G = Z.shape
        S = P.shape[1]
        D = G + 1
        Z_aug = np.column_stack([np.ones(N), Z])
        Phi = (P[:, :, None] * Z_aug[:, None, :]).reshape(N, S * D)

        # Empirical Bayes hierarchical prior: shrink regime-specific slopes toward global linear model
        beta_global = np.linalg.solve(Z_aug.T @ Z_aug + 1.0 * np.eye(D), Z_aug.T @ y)
        prior = np.tile(beta_global, S)
        A = Phi.T @ Phi + self.ridge * np.eye(S * D)
        b = Phi.T @ y + self.ridge * prior
        self.theta_ = np.linalg.solve(A, b).reshape(S, D)
        return self

    def _filter_matrix(self, pc_scores):
        return np.column_stack([kf.filter(pc_scores[:, g]) for g, kf in enumerate(self.kfs_)])

    def predict(self, pc_scores, regime_posterior):
        z_hat = self._filter_matrix(pc_scores)
        z_aug = np.column_stack([np.ones(len(z_hat)), z_hat])
        local_preds = z_aug @ self.theta_.T
        return np.clip(np.sum(regime_posterior * local_preds, axis=1), 0.0, 1.0)

    def count_free_parameters(self):
        return int(len(self.kfs_) * SubsystemKalman1D.count_free_parameters() + self.theta_.size)
