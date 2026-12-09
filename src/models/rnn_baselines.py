"""Unidirectional LSTM reference for continuous mission performance (Section 4.1)."""
from time import perf_counter

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from torch import nn

from src.preprocessing.grouped_pca import log_transform
from src.preprocessing.pipeline import require_training


class _CausalLSTMRegressorNet(nn.Module):
    def __init__(self, input_dim=15, hidden_dim=32, dropout=0.1):
        super().__init__()
        self.rnn = nn.LSTM(input_size=input_dim, hidden_size=hidden_dim, num_layers=1, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        out, _ = self.rnn(x)
        return torch.sigmoid(self.head(self.drop(out))).squeeze(-1)

    def forward_step(self, x_t, state):
        out, next_state = self.rnn(x_t[:, None, :], state)
        pred = torch.sigmoid(self.head(out[:, 0, :])).squeeze(-1)
        return pred, next_state


class LSTMDirectRegressor:
    def __init__(self, seed=20261124, hidden_dim=32, lr=1e-3, weight_decay=1e-4,
                 max_epochs=60, batch_size=32, patience=10, dropout=0.1):
        # Preserve the preprocessing of the archived direct-regression reference.
        # log_transform resolves the original index 2 at position 0 in this list.
        self.indices = [2]
        self.seed = int(seed)
        self.hidden_dim = hidden_dim
        self.lr = lr
        self.weight_decay = weight_decay
        self.max_epochs = max_epochs
        self.batch_size = batch_size
        self.patience = patience
        self.dropout = dropout

    def _transform_inputs(self, raw_x):
        logged = log_transform(raw_x, self.indices)
        return self.scaler_.transform(logged).astype(np.float32)

    @threadpool_limits.wrap(limits=1)
    def fit(self, train_data):
        self.train_ids_ = require_training(train_data)
        rng = np.random.default_rng(self.seed + 303)
        torch.manual_seed(self.seed + 303)

        raw_logged = [log_transform(traj["X_raw"], self.indices) for traj in train_data]
        self.scaler_ = StandardScaler().fit(np.concatenate(raw_logged, axis=0))

        X_all = np.stack([self.scaler_.transform(arr).astype(np.float32) for arr in raw_logged])
        y_all = np.stack([np.asarray(traj["F_true"], dtype=np.float32) for traj in train_data])

        n_total, _, input_dim = X_all.shape
        n_val = max(1, min(n_total - 1, max(5, int(round(0.15 * n_total))))) if n_total >= 4 else 0
        perm = rng.permutation(n_total)
        val_idx = perm[:n_val]
        tr_idx = perm[n_val:] if n_val > 0 else perm

        X_tr = torch.from_numpy(X_all[tr_idx])
        y_tr = torch.from_numpy(y_all[tr_idx])
        X_val = torch.from_numpy(X_all[val_idx]) if n_val > 0 else None
        y_val = torch.from_numpy(y_all[val_idx]) if n_val > 0 else None

        self.net_ = _CausalLSTMRegressorNet(input_dim=input_dim, hidden_dim=self.hidden_dim, dropout=self.dropout)
        optimizer = torch.optim.Adam(self.net_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        criterion = nn.MSELoss()

        best_val = float("inf")
        best_state = None
        wait = 0

        for _ in range(self.max_epochs):
            self.net_.train()
            order = rng.permutation(len(tr_idx))
            for start in range(0, len(tr_idx), self.batch_size):
                batch = order[start:start + self.batch_size]
                preds = self.net_(X_tr[batch])
                loss = criterion(preds, y_tr[batch])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            if X_val is not None:
                self.net_.eval()
                with torch.no_grad():
                    val_loss = float(criterion(self.net_(X_val), y_val).item())
                if val_loss < best_val - 1e-6:
                    best_val = val_loss
                    best_state = {k: v.detach().clone() for k, v in self.net_.state_dict().items()}
                    wait = 0
                else:
                    wait += 1
                    if wait >= self.patience:
                        break

        if best_state is not None:
            self.net_.load_state_dict(best_state)
        self.net_.eval()
        return self

    def predict_curve(self, test_traj):
        self.net_.eval()
        x_std = self._transform_inputs(test_traj["X_raw"])
        x_tensor = torch.from_numpy(x_std)
        horizon = len(x_std)
        preds = np.empty(horizon, dtype=float)
        delays = []
        state = None
        with torch.no_grad():
            for t in range(horizon):
                started = perf_counter()
                p_t, state = self.net_.forward_step(x_tensor[t:t + 1], state)
                preds[t] = float(p_t[0].item())
                delays.append((perf_counter() - started) * 1000.0)
        self.step_latency_ms_ = delays
        return preds

    def count_free_parameters(self):
        return sum(p.numel() for p in self.net_.parameters() if p.requires_grad)
