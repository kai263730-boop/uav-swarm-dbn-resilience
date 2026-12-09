import numpy as np
from scipy.integrate import trapezoid

from src.preprocessing.pipeline import require_training


def calibrate_utility(train_data):
    require_training(train_data)
    truth_available = ["F_true" in trajectory for trajectory in train_data]
    if not any(truth_available):
        return np.array([1.0, 0.5, 0.0])
    if not all(truth_available):
        raise ValueError("Utility calibration requires either complete truth or no truth")
    truth = np.concatenate([trajectory["F_true"] for trajectory in train_data])
    labels = np.concatenate([trajectory["C_labels"] for trajectory in train_data])
    if any(not np.any(labels == state) for state in range(3)):
        raise ValueError("All three capability states are required for utility calibration")
    return np.array([truth[labels == state].mean() for state in range(3)])


def performance(posterior, utility):
    return np.asarray(posterior) @ np.asarray(utility)


def calibrate_activity_readout(train_data, prior_strength=5.0):
    """Empirical Bayes hierarchical shrinkage readout over 3^M activity states."""
    w_C = calibrate_utility(train_data)
    truth = np.concatenate([trajectory["F_true"] for trajectory in train_data])
    A = np.concatenate([trajectory["A_labels"] for trajectory in train_data])
    C = np.concatenate([trajectory["C_labels"] for trajectory in train_data])
    m = A.shape[1]
    powers = 3 ** np.arange(m - 1, -1, -1)
    a_idx = A @ powers
    global_mean = float(truth.mean())
    n_states = 3 ** m
    w_A = np.empty(n_states, dtype=float)
    for idx in range(n_states):
        mask = a_idx == idx
        cnt = int(mask.sum())
        if cnt > 0:
            prior_val = float(w_C[C[mask]].mean())
            w_A[idx] = (truth[mask].sum() + prior_strength * prior_val) / (cnt + prior_strength)
        else:
            w_A[idx] = global_mean
    return w_A


def resilience(curve, t_d, t_r, t_0, step_size=1.0):
    if not 0 <= t_0 < t_d < t_r < len(curve) or step_size <= 0:
        raise ValueError("Invalid resilience integration window")
    baseline = curve[t_0]
    if baseline <= 0:
        raise ValueError("Resilience requires positive pre-disturbance performance")
    return float(trapezoid(curve[t_d:t_r + 1], dx=step_size) / (baseline * (t_r - t_d) * step_size))


def evaluate_curve(curve, trajectory):
    reference = trajectory["F_true"]
    window = (trajectory["t_d"], trajectory["t_r"], trajectory["t_0"])
    error = curve - reference
    estimate, actual = resilience(curve, *window), resilience(reference, *window)
    return {"rmse": float(np.sqrt(np.mean(error ** 2))), "mae": float(np.mean(abs(error))),
            "r": estimate, "r_true": actual, "r_abs_error": abs(estimate - actual)}
