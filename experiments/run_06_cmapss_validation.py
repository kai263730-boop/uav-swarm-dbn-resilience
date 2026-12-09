"""External validation on the public NASA C-MAPSS FD001 turbofan degradation benchmark.

Verifies that grouped PCA + 1D-GMM pure-likelihood virtual evidence generalizes beyond
synthetic UAV swarm simulations to an independent multi-sensor benchmark without requiring
ground-truth subsystem regime labels during offline GMM calibration.
"""
import json
import sys
import urllib.request
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from factor_analyzer.factor_analyzer import calculate_bartlett_sphericity, calculate_kmo
from scipy.special import softmax
from scipy.stats import norm, wilcoxon
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.hybrid_clg_readout import SwitchingCLGReadout
from src.models.raw_dbn_noisymax import NoisyMax
from src.models.rnn_baselines import _CausalLSTMRegressorNet

torch.set_num_threads(1)

DATA_DIR = ROOT / "data" / "external" / "cmapss"
OUT_DIR = ROOT / "results" / "external_cmapss"
FIG_DIRS = [ROOT / "outputs" / "figures", ROOT / "paper_en" / "figures"]

CMAPSS_BASE_URL = "https://raw.githubusercontent.com/hankroark/Turbofan-Engine-Degradation/master/CMAPSSData"
RUL_CAP = 125.0
HI_THRESHOLDS = (0.75, 0.35)

# Three physical subsystem groups across the 12 degradation-informative FD001 sensors
GROUPS = [
    ("Thermal", ["s2", "s3", "s4", "s17"], "s4", -1),
    ("Pressure_Flow", ["s7", "s11", "s12", "s15", "s20", "s21"], "s7", +1),
    ("Fan_Speed", ["s8", "s13"], "s8", -1),
]
ALL_SENSORS = [s for _, cols, _, _ in GROUPS for s in cols]


def ensure_cmapss_files():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for fname in ("train_FD001.txt", "test_FD001.txt", "RUL_FD001.txt"):
        dst = DATA_DIR / fname
        if not dst.exists():
            urllib.request.urlretrieve(f"{CMAPSS_BASE_URL}/{fname}", dst)


def load_cmapss_fd001():
    ensure_cmapss_files()
    cols = ["unit", "cycle", "op1", "op2", "op3"] + [f"s{i}" for i in range(1, 22)]
    train_df = pd.read_csv(DATA_DIR / "train_FD001.txt", sep=r"\s+", header=None, names=cols)
    test_df = pd.read_csv(DATA_DIR / "test_FD001.txt", sep=r"\s+", header=None, names=cols)
    rul_test = pd.read_csv(DATA_DIR / "RUL_FD001.txt", sep=r"\s+", header=None, names=["rul"])["rul"].to_numpy()

    def build(df, rul_end=None):
        trajs = []
        for uid, g in df.groupby("unit"):
            g = g.sort_values("cycle")
            max_c = g["cycle"].max()
            rul = (max_c - g["cycle"].to_numpy(dtype=float)) if rul_end is None else (
                (max_c - g["cycle"].to_numpy(dtype=float)) + float(rul_end[uid - 1])
            )
            trajs.append({
                "uid": int(uid),
                "df": g,
                "F_true": np.clip(rul / RUL_CAP, 0.0, 1.0),
                "rul": rul,
            })
        return trajs

    return build(train_df), build(test_df, rul_test)


def discretize_hi(hi):
    return np.where(hi >= HI_THRESHOLDS[0], 0, np.where(hi >= HI_THRESHOLDS[1], 1, 2)).astype(np.int8)


def fit_grouped_pca_gmm(train_trajs, seed=42):
    X_tr = pd.concat([t["df"][ALL_SENSORS] for t in train_trajs], ignore_index=True)
    C_tr = np.concatenate([discretize_hi(t["F_true"]) for t in train_trajs])

    # Balanced stratified sampling using ONLY top-level C(t) regime (zero hidden subsystem labels)
    rng = np.random.default_rng(seed)
    idx_bal = np.concatenate([
        rng.choice(np.flatnonzero(C_tr == s), size=min(int((C_tr == s).sum()), 4000), replace=False)
        for s in range(3)
    ])

    scalers, pcas, gmms, hard_cuts, diagnostics = {}, {}, {}, {}, {}
    for gname, gcols, ref_col, ref_sign in GROUPS:
        X_g = X_tr[gcols].to_numpy(dtype=float)
        sc = StandardScaler().fit(X_g)
        Z_std = sc.transform(X_g)
        _, kmo = calculate_kmo(Z_std) if len(gcols) >= 3 else (None, float("nan"))
        chi2, pval = calculate_bartlett_sphericity(Z_std)
        pca_full = PCA(svd_solver="full").fit(Z_std)
        eigs = pca_full.explained_variance_ * (len(Z_std) - 1) / len(Z_std)

        # Kaiser's criterion (eig1 > 1, eig2 < 1) selects k_g = 1 for every C-MAPSS physical group
        if not (eigs[0] > 1.0 and (len(eigs) == 1 or eigs[1] < 1.0)):
            raise ValueError(f"{gname}: Kaiser's criterion does not yield k_g=1 (eigs={eigs[:2]})")
        comp = pca_full.components_[0:1].copy()
        if comp[0, gcols.index(ref_col)] * ref_sign < 0:
            comp[0] *= -1
        scores = (Z_std @ comp.T).ravel()

        scores_bal = scores[idx_bal]
        c_bal = C_tr[idx_bal]
        means_init = np.array([np.median(scores_bal[c_bal == s]) for s in range(3)])[:, None]
        gmm = GaussianMixture(
            n_components=3, covariance_type="diag", reg_covar=0.05,
            means_init=means_init, random_state=seed, max_iter=300,
        ).fit(scores_bal[:, None])
        order = np.argsort(gmm.means_[:, 0])[::-1]
        means = gmm.means_[order, 0]
        variances = gmm.covariances_[order, 0]

        cuts = []
        for hi, lo in ((0, 1), (1, 2)):
            mh, ml, vh, vl = means[hi], means[lo], variances[hi], variances[lo]
            d = mh - ml
            roots = np.roots([1 / vl - 1 / vh, 2 * d / vh, -(d ** 2) / vh + np.log(vl / vh)])
            between = [float(r.real + ml) for r in roots if abs(r.imag) < 1e-8 and 0 < r.real < d]
            cuts.append(between[0] if len(between) == 1 else 0.5 * (mh + ml))

        scalers[gname] = sc
        pcas[gname] = comp
        gmms[gname] = (means, variances)
        hard_cuts[gname] = cuts
        diagnostics[gname] = {
            "n_sensors": len(gcols),
            "sensors": gcols,
            "kmo": None if np.isnan(kmo) else float(kmo),
            "bartlett_chi2": float(chi2),
            "bartlett_p": float(pval),
            "pc1_var_explained_pct": float(100.0 * pca_full.explained_variance_ratio_[0]),
            "eig1": float(eigs[0]),
            "eig2": float(eigs[1]),
            "gmm_means": [float(v) for v in means],
            "gmm_variances": [float(v) for v in variances],
            "hard_cutoffs": [float(v) for v in cuts],
        }
    return scalers, pcas, gmms, hard_cuts, diagnostics


def transform_trajs(trajs, scalers, pcas, gmms, hard_cuts):
    out = []
    for t in trajs:
        liks, hstates = [], []
        for gname, gcols, _, _ in GROUPS:
            z = (scalers[gname].transform(t["df"][gcols].to_numpy(dtype=float)) @ pcas[gname].T).ravel()
            means, variances = gmms[gname]
            lik = softmax(norm.logpdf(z[:, None], means, np.sqrt(variances)), axis=-1)
            c0, c1 = hard_cuts[gname]
            st = np.where(z >= c0, 0, np.where(z >= c1, 1, 2)).astype(np.int8)
            liks.append(lik)
            hstates.append(st)
        out.append({
            "uid": t["uid"],
            "X_raw": t["df"][ALL_SENSORS].to_numpy(dtype=float),
            "likelihoods": np.stack(liks, axis=1),
            "pc_states": np.stack(hstates, axis=1),
            "C": discretize_hi(t["F_true"]),
            "F_true": t["F_true"],
        })
    return out


def fit_2layer_dbn(tr_list, alpha=0.3, max_iter=25, tol=1e-4, hard=False):
    K_pc, S = 3, 27
    powers = 3 ** np.arange(K_pc - 1, -1, -1)
    z_grid = np.array([(s // powers) % 3 for s in range(S)])

    pi_Z, T_Z = [], []
    for j in range(K_pc):
        c0, ct = np.full(3, alpha), np.full((3, 3), alpha)
        for d in tr_list:
            z = d["pc_states"][:, j]
            c0[z[0]] += 1
            np.add.at(ct, (z[:-1], z[1:]), 1)
        pi_Z.append(c0 / c0.sum())
        T_Z.append(ct / ct.sum(axis=1, keepdims=True))
    c_init, c_trans = np.full((S, 3), alpha), np.full((S, 3, 3), alpha)
    for d in tr_list:
        zi, C = d["pc_states"] @ powers, d["C"]
        c_init[zi[0], C[0]] += 1
        np.add.at(c_trans, (zi[1:], C[:-1], C[1:]), 1)
    c_init /= c_init.sum(axis=1, keepdims=True)
    c_trans /= c_trans.sum(axis=2, keepdims=True)
    if hard:
        return pi_Z, T_Z, c_init, c_trans, None

    prev_ll = -np.inf
    last_gammas = None
    for it in range(max_iter):
        pi0, T_joint = np.ones(S), np.ones((S, S))
        for j in range(K_pc):
            pi0 *= pi_Z[j][z_grid[:, j]]
            T_joint *= T_Z[j][z_grid[:, j][:, None], z_grid[:, j][None, :]]
        n_pi = [np.full(3, alpha) for _ in range(K_pc)]
        n_T = [np.full((3, 3), alpha) for _ in range(K_pc)]
        n_c0, n_ct = np.full((S, 3), alpha), np.full((S, 3, 3), alpha)
        total_ll = 0.0
        gammas = []
        for d in tr_list:
            lik, C = d["likelihoods"], d["C"]
            Tn = len(C)
            emit = np.ones((Tn, S))
            for j in range(K_pc):
                emit *= lik[:, j, :][:, z_grid[:, j]]
            obs = emit.copy()
            obs[0] *= c_init[:, C[0]]
            obs[1:] *= c_trans[:, C[:-1], C[1:]].T
            af, sc = np.zeros((Tn, S)), np.zeros(Tn)
            a = pi0 * obs[0]
            sc[0] = max(a.sum(), 1e-300)
            af[0] = a / sc[0]
            for t in range(1, Tn):
                a = (af[t - 1] @ T_joint) * obs[t]
                sc[t] = max(a.sum(), 1e-300)
                af[t] = a / sc[t]
            total_ll += float(np.log(sc).sum())
            bb = np.ones((Tn, S))
            for t in range(Tn - 2, -1, -1):
                bb[t] = (T_joint @ (obs[t + 1] * bb[t + 1])) / max(sc[t + 1], 1e-300)
            gamma = af * bb
            gamma /= np.maximum(gamma.sum(axis=1, keepdims=True), 1e-300)
            gammas.append(gamma)
            n_c0[:, C[0]] += gamma[0]
            for t in range(1, Tn):
                n_ct[:, C[t - 1], C[t]] += gamma[t]
            for j in range(K_pc):
                for sv in range(3):
                    n_pi[j][sv] += gamma[0, z_grid[:, j] == sv].sum()
            xi_sum = (af[:-1].T @ (obs[1:] * bb[1:] / np.maximum(sc[1:, None], 1e-300))) * T_joint
            for j in range(K_pc):
                for u in range(3):
                    mu = z_grid[:, j] == u
                    for v in range(3):
                        n_T[j][u, v] += xi_sum[np.ix_(mu, z_grid[:, j] == v)].sum()
        pi_Z = [c / c.sum() for c in n_pi]
        T_Z = [c / c.sum(axis=1, keepdims=True) for c in n_T]
        c_init = n_c0 / n_c0.sum(axis=1, keepdims=True)
        c_trans = n_ct / n_ct.sum(axis=2, keepdims=True)
        last_gammas = gammas
        if it > 0 and abs(total_ll - prev_ll) / (abs(prev_ll) + 1e-12) < tol:
            break
        prev_ll = total_ll
    return pi_Z, T_Z, c_init, c_trans, last_gammas


def filter_2layer_dbn(model, d, hard=False):
    pi_Z, T_Z, c_init, c_trans, _ = model
    S = 27
    powers = 3 ** np.arange(2, -1, -1)
    z_grid = np.array([(s // powers) % 3 for s in range(S)])
    pi0, T_joint = np.ones(S), np.ones((S, S))
    for j in range(3):
        pi0 *= pi_Z[j][z_grid[:, j]]
        T_joint *= T_Z[j][z_grid[:, j][:, None], z_grid[:, j][None, :]]
    Tn = len(d["F_true"])
    if hard:
        emit = np.zeros((Tn, S))
        emit[np.arange(Tn), d["pc_states"] @ powers] = 1.0
    else:
        lik = d["likelihoods"]
        emit = np.ones((Tn, S))
        for j in range(3):
            emit *= lik[:, j, :][:, z_grid[:, j]]
    c_post, z_post = np.zeros((Tn, 3)), np.zeros((Tn, S))
    belief = (pi0 * emit[0])[:, None] * c_init
    belief /= max(belief.sum(), 1e-300)
    c_post[0], z_post[0] = belief.sum(axis=0), belief.sum(axis=1)
    for t in range(1, Tn):
        pred_z = T_joint.T @ belief
        belief = np.einsum("zc,zcd->zd", pred_z, c_trans) * emit[t][:, None]
        belief /= max(belief.sum(), 1e-300)
        c_post[t], z_post[t] = belief.sum(axis=0), belief.sum(axis=1)
    return c_post, z_post


def generate_cmapss_figure(curves_df, per_engine_df, summary_df):
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial"],
        "font.size": 8.5,
        "axes.titlesize": 9.2,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 7.5,
    })

    fig, axes = plt.subplots(1, 2, figsize=(6.89, 2.95), dpi=350, gridspec_kw={"width_ratios": [1.18, 1.0]})

    # Panel (a): Representative test engine health-index tracking
    ax = axes[0]
    t = curves_df["cycle"].to_numpy()
    ax.plot(t, curves_df["f_true"], color="#111111", lw=1.7, label="Ground truth HI(t)")
    ax.plot(t, curves_df["raw_noisymax"], color="#D95F02", lw=1.0, ls=":", alpha=0.85, label="Raw Noisy-MAX DBN")
    ax.plot(t, curves_df["pca_hard"], color="#7570B3", lw=1.0, ls="--", alpha=0.75, label="PCA + Hard-Threshold DBN")
    ax.plot(t, curves_df["hybrid_clg"], color="#1B9E77", lw=1.7, label="Proposed (Hybrid CLG-DBN)")
    ax.plot(t, curves_df["lstm"], color="#E6AB02", lw=1.1, ls="-.", alpha=0.9, label="LSTM (Direct Regression)")
    uid = int(curves_df["uid"].iloc[0])
    ax.set_title(f"(a) Health-Index Tracking (Engine #{uid})", fontweight="bold", fontsize=8.8, pad=6)
    ax.set_xlabel("Operating Cycle")
    ax.set_ylabel("Normalized Health Index HI(t)")
    ax.set_ylim(-0.04, 1.08)
    ax.grid(True, ls="--", alpha=0.35, lw=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower left", frameon=True, framealpha=0.9, edgecolor="#CCCCCC", ncol=1)

    # Panel (b): Per-engine RMSE distribution across all 100 test engines
    ax2 = axes[1]
    order = ["raw_noisymax", "pca_hard", "pca_gmm", "hybrid_clg", "lstm"]
    pmap = dict(zip(summary_df["model"], summary_df["free_params"]))
    labels = [
        f"Raw\nNoisy-MAX\n({pmap['raw_noisymax']:,})",
        f"PCA+Hard\nDBN\n({pmap['pca_hard']:,})",
        f"Discrete\nPCA-GMM\n({pmap['pca_gmm']:,})",
        f"Hybrid\nCLG-DBN\n({pmap['hybrid_clg']:,})",
        f"LSTM\nRef.\n({pmap['lstm']:,})",
    ]
    colors = ["#D95F02", "#7570B3", "#66A61E", "#1B9E77", "#E6AB02"]
    data = [per_engine_df[per_engine_df["model"] == k]["rmse"].to_numpy() for k in order]

    bp = ax2.boxplot(
        data, positions=np.arange(len(order)), widths=0.52, patch_artist=True,
        showfliers=False, medianprops={"color": "#111111", "lw": 1.3},
        whiskerprops={"color": "#555555", "lw": 0.9}, capprops={"color": "#555555", "lw": 0.9},
    )
    for patch, col in zip(bp["boxes"], colors):
        patch.set_facecolor(col)
        patch.set_alpha(0.35)
        patch.set_edgecolor(col)
        patch.set_linewidth(1.1)

    means = [float(np.mean(d)) for d in data]
    ax2.scatter(np.arange(len(order)), means, color=colors, edgecolor="#111111", s=28, zorder=5, label="Mean RMSE")
    for idx, m in enumerate(means):
        ax2.text(idx, m + 0.014, f"{m:.4f}", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color="#222222")

    ax2.set_xticks(np.arange(len(order)))
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("Per-Engine Tracking RMSE")
    ax2.set_title("(b) Per-Engine RMSE (N = 100, Params)", fontweight="bold", fontsize=8.8, pad=6)
    ax2.set_ylim(0.0, 0.44)
    ax2.grid(True, axis="y", ls="--", alpha=0.35, lw=0.6)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout(pad=1.0, w_pad=1.8)
    for d in FIG_DIRS:
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / "fig_cmapss_external_en.png", dpi=350, bbox_inches="tight")
        fig.savefig(d / "fig_cmapss_external_en.pdf", bbox_inches="tight")
    plt.close(fig)


@threadpool_limits.wrap(limits=1)
def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train_trajs, test_trajs = load_cmapss_fd001()

    scalers, pcas, gmms, hard_cuts, diagnostics = fit_grouped_pca_gmm(train_trajs, seed=42)
    tr_data = transform_trajs(train_trajs, scalers, pcas, gmms, hard_cuts)
    te_data = transform_trajs(test_trajs, scalers, pcas, gmms, hard_cuts)

    all_F = np.concatenate([d["F_true"] for d in tr_data])
    all_C = np.concatenate([d["C"] for d in tr_data])
    w_C = np.array([all_F[all_C == s].mean() for s in range(3)])
    gmean = float(all_F.mean())

    # 1. Raw Noisy-MAX DBN (12 raw hard-discretized sensors -> C(t))
    X_tr_raw = np.concatenate([d["X_raw"] for d in tr_data], axis=0)
    sensor_signs = np.array([1 if np.corrcoef(X_tr_raw[:, i], all_F)[0, 1] >= 0 else -1 for i in range(12)])
    raw_cuts = []
    for i in range(12):
        vals = X_tr_raw[:, i] * sensor_signs[i]
        q = np.quantile(vals, [0.33, 0.67])
        raw_cuts.append((q[1], q[0]))

    def to_raw_states(X):
        st = np.zeros(X.shape, dtype=np.int8)
        for i in range(12):
            v = X[:, i] * sensor_signs[i]
            hi, lo = raw_cuts[i]
            st[:, i] = np.where(v >= hi, 0, np.where(v >= lo, 1, 2))
        return st

    Z_raw_tr = np.concatenate([to_raw_states(d["X_raw"]) for d in tr_data], axis=0)
    Z_prev, C_prev, C_curr = [], [], []
    for d in tr_data:
        zs = to_raw_states(d["X_raw"])
        cs = d["C"]
        Z_prev.append(zs[1:])
        C_prev.append(cs[:-1])
        C_curr.append(cs[1:])
    gate_init = NoisyMax(12).fit(Z_raw_tr, all_C)
    gate_trans = NoisyMax(13).fit(np.column_stack([np.concatenate(Z_prev), np.concatenate(C_prev)]), np.concatenate(C_curr))
    nm_params = int(gate_init.factor_count * 2 + gate_trans.factor_count * 2)

    def pred_noisymax(d):
        zs = to_raw_states(d["X_raw"])
        Tn = len(zs)
        c_post = np.zeros((Tn, 3))
        c_post[0] = gate_init.predict(zs[0:1])[0]
        for k in range(1, Tn):
            p_t = np.zeros(3)
            for cp in range(3):
                p_t += c_post[k - 1, cp] * gate_trans.predict(np.append(zs[k], cp)[None, :])[0]
            c_post[k] = p_t / max(p_t.sum(), 1e-300)
        return c_post @ w_C

    # 2. Compact Grouped-PCA DBNs (PCA+Hard and Proposed PCA-GMM)
    m_hard = fit_2layer_dbn(tr_data, hard=True)
    m_gmm = fit_2layer_dbn(tr_data, hard=False)
    dbn_params = 3 * (2 + 6) + 27 * 2 + 27 * 3 * 2  # 24 + 54 + 162 = 240 -> exact count

    powers = 3 ** np.arange(2, -1, -1)
    all_Z_idx = np.concatenate([d["pc_states"] @ powers for d in tr_data])
    w_Z_hard = np.array([(all_F[all_Z_idx == s].sum() + 5.0 * gmean) / ((all_Z_idx == s).sum() + 5.0) for s in range(27)])
    all_gamma = np.concatenate(m_gmm[4], axis=0)
    w_Z_soft = (all_gamma.T @ all_F + 5.0 * gmean) / (all_gamma.sum(axis=0) + 5.0)

    # 2b. Hybrid CLG-DBN (3-switch SLDS on top of Discrete PCA-GMM)
    def get_pc_scores(trajs):
        return [
            np.column_stack([(scalers[gn].transform(t["df"][gc].to_numpy(dtype=float)) @ pcas[gn].T).ravel() for gn, gc, _, _ in GROUPS])
            for t in trajs
        ]
    tr_pcs_cm = get_pc_scores(train_trajs)
    te_pcs_cm = get_pc_scores(test_trajs)
    tr_p3_cm = [filter_2layer_dbn(m_gmm, d, False)[0] for d in tr_data]
    clg_cm = SwitchingCLGReadout(ridge=20.0).fit(tr_pcs_cm, tr_p3_cm, [d["F_true"] for d in tr_data])
    clg_params = dbn_params + clg_cm.count_free_parameters()
    te_pc_map = {t["uid"]: s for t, s in zip(test_trajs, te_pcs_cm)}

    # 3. Direct-regression LSTM reference (12 sensors, 85/15 train/val early stopping)
    sc_lstm = StandardScaler().fit(X_tr_raw)
    rng_lstm = np.random.default_rng(42)
    perm_lstm = rng_lstm.permutation(len(tr_data))
    val_engines = [tr_data[i] for i in perm_lstm[:15]]
    trn_engines = [tr_data[i] for i in perm_lstm[15:]]
    torch.manual_seed(42)
    net = _CausalLSTMRegressorNet(input_dim=12, hidden_dim=32, dropout=0.1)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.MSELoss()
    best_val, best_state, wait = float("inf"), None, 0
    for _ in range(80):
        net.train()
        for idx in rng_lstm.permutation(len(trn_engines)):
            d = trn_engines[idx]
            x = torch.from_numpy(sc_lstm.transform(d["X_raw"]).astype(np.float32))[None]
            y = torch.from_numpy(d["F_true"].astype(np.float32))[None]
            opt.zero_grad()
            loss_fn(net(x), y).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            val_loss = float(np.mean([
                loss_fn(
                    net(torch.from_numpy(sc_lstm.transform(d["X_raw"]).astype(np.float32))[None]),
                    torch.from_numpy(d["F_true"].astype(np.float32))[None],
                ).item()
                for d in val_engines
            ]))
        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= 10:
                break
    if best_state is not None:
        net.load_state_dict(best_state)
    net.eval()
    lstm_params = sum(p.numel() for p in net.parameters() if p.requires_grad)

    predictors = {
        "raw_noisymax": (pred_noisymax, nm_params),
        "pca_hard": (lambda d: filter_2layer_dbn(m_hard, d, True)[1] @ w_Z_hard, dbn_params),
        "pca_gmm": (lambda d: filter_2layer_dbn(m_gmm, d, False)[1] @ w_Z_soft, dbn_params),
        "hybrid_clg": (lambda d: clg_cm.predict(te_pc_map[d["uid"]], filter_2layer_dbn(m_gmm, d, False)[0]), clg_params),
        "lstm": (lambda d: net(torch.from_numpy(sc_lstm.transform(d["X_raw"]).astype(np.float32))[None]).detach().numpy()[0], lstm_params),
    }

    per_engine_rows = []
    all_curves = {}
    for d in te_data:
        f = d["F_true"]
        r_true = float(np.trapezoid(f) / max(len(f) - 1, 1))
        c_dict = {"uid": d["uid"], "cycle": np.arange(1, len(f) + 1), "f_true": f}
        for key, (fn, n_par) in predictors.items():
            pred = fn(d)
            c_dict[key] = pred
            r_pred = float(np.trapezoid(pred) / max(len(f) - 1, 1))
            per_engine_rows.append({
                "uid": d["uid"],
                "model": key,
                "free_params": n_par,
                "rmse": float(np.sqrt(np.mean((pred - f) ** 2))),
                "mae": float(np.mean(np.abs(pred - f))),
                "r_true": r_true,
                "r_pred": r_pred,
                "r_abs_error": abs(r_pred - r_true),
                "r_signed_bias": r_pred - r_true,
            })
        all_curves[d["uid"]] = pd.DataFrame(c_dict)

    per_engine_df = pd.DataFrame(per_engine_rows)
    per_engine_df.to_csv(OUT_DIR / "cmapss_fd001_by_engine.csv", index=False)

    summary_rows = []
    for key in ("raw_noisymax", "pca_hard", "pca_gmm", "hybrid_clg", "lstm"):
        sub = per_engine_df[per_engine_df["model"] == key]
        summary_rows.append({
            "model": key,
            "free_params": int(sub["free_params"].iloc[0]),
            "rmse_mean": float(sub["rmse"].mean()),
            "rmse_sd": float(sub["rmse"].std(ddof=1)),
            "mae_mean": float(sub["mae"].mean()),
            "r_abs_error_mean": float(sub["r_abs_error"].mean()),
            "r_signed_bias_mean": float(sub["r_signed_bias"].mean()),
        })
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(OUT_DIR / "cmapss_fd001_summary.csv", index=False)

    # Paired Wilcoxon tests vs Hybrid CLG-DBN
    piv_r = per_engine_df.pivot(index="uid", columns="model", values="rmse")
    piv_dr = per_engine_df.pivot(index="uid", columns="model", values="r_abs_error")
    wilc_rows = []
    for base in ("raw_noisymax", "pca_hard", "pca_gmm", "lstm"):
        wilc_rows.append({
            "baseline": base,
            "p_rmse": float(wilcoxon(piv_r["hybrid_clg"], piv_r[base]).pvalue),
            "p_r_abs_error": float(wilcoxon(piv_dr["hybrid_clg"], piv_dr[base]).pvalue),
            "n_engines": len(piv_r),
        })
    wilc_df = pd.DataFrame(wilc_rows)
    wilc_df.to_csv(OUT_DIR / "cmapss_fd001_wilcoxon.csv", index=False)

    # Pick a long, clearly degrading test engine (e.g., unit with >=160 cycles and final HI < 0.25)
    candidates = [d["uid"] for d in te_data if len(d["F_true"]) >= 160 and d["F_true"][-1] < 0.25]
    rep_uid = candidates[0] if candidates else 31
    rep_df = all_curves[rep_uid]
    rep_df.to_csv(OUT_DIR / "cmapss_fd001_rep_curve.csv", index=False)

    (OUT_DIR / "cmapss_fd001_diagnostics.json").write_text(
        json.dumps({"raw_full_cpt_free_params": int(2 * 3 ** 12 + 2 * 3 ** 13), "rep_uid": rep_uid, "groups": diagnostics}, indent=2),
        encoding="utf-8",
    )

    generate_cmapss_figure(rep_df, per_engine_df, summary_df)
    print("=== NASA C-MAPSS FD001 Summary (100 Test Engines) ===")
    print(summary_df.to_string(index=False))
    print("\n=== Paired Wilcoxon (Proposed Hybrid CLG-DBN vs Baselines) ===")
    print(wilc_df.to_string(index=False))
    print(f"\nRepresentative engine plotted: #{rep_uid} (len={len(rep_df)}, end HI={rep_df['f_true'].iloc[-1]:.2f})")


if __name__ == "__main__":
    main()
