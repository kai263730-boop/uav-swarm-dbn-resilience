"""Reproducible structural stress tests for the Hybrid CLG-DBN framework (Tables 8 and 9):
1. Cross-subsystem coupling stress test (rho_cross in {0.0, 0.3, 0.5}) with Global PCA ablation.
2. Multi-factor subsystem scalability stress test (N = 16 raw indicators, k_g = 2, K_PC = 4).
"""
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

from experiments.common import config_from_cli
from src.evaluation.metrics import calibrate_activity_readout, calibrate_utility, evaluate_curve, performance
from src.models.pca_dbn_gmm import PCADBNGMM
from src.models.pca_dbn_hard import PCADBNHard
from src.models.raw_dbn_full import RawDBNFull
from src.models.raw_dbn_noisymax import RawDBNNoisyMax
from src.preprocessing.gmm_likelihood import PureLikelihoodGMM
from src.preprocessing.pipeline import FeaturePipeline, require_training
from src.simulator.disturbance import draw_disturbance
from src.simulator.uav_swarm_env import three_states


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results" / "main_and_stress"
SCENARIOS = ("link_interference", "node_loss", "rerouting_recovery")


class _SimplePCAWrapper:
    def __init__(self, groups, transform_fn):
        self.groups = groups
        self._fn = transform_fn

    def transform(self, X):
        return self._fn(X)


class _CustomPipeline:
    """Minimal FeaturePipeline-compatible adapter for Global PCA and Split-4 stress tests."""

    def __init__(self, train_ids, groups, pca_transform_fn, gmms, pc_names,
                 pc_parents, raw_parents, raw_transform_fn):
        self.train_ids_ = train_ids
        self.pca = _SimplePCAWrapper(groups, pca_transform_fn)
        self.gmms_ = gmms
        self.pc_names_ = pc_names
        self._pc_parents = pc_parents
        self._raw_parents = raw_parents
        self._raw_transform_fn = raw_transform_fn
        ths = []
        for g in gmms:
            try:
                ths.append(g.compute_optimal_hard_thresholds())
            except ValueError:
                m = g.means_
                ths.append((0.5 * (m[0] + m[1]), 0.5 * (m[1] + m[2])))
        self.pc_thresholds_ = np.array(ths)

    def parents(self, raw=False):
        return self._raw_parents if raw else self._pc_parents

    def transform(self, trajectory):
        X = trajectory["X_raw"]
        proj = self.pca.transform(X)
        pcs = np.column_stack([proj[g["id"]] for g in self.pca.groups])
        likelihoods = np.stack([g.compute_pure_likelihood(pcs[:, i]) for i, g in enumerate(self.gmms_)], axis=1)
        return {
            "pcs": pcs,
            "likelihoods": likelihoods,
            "pc_states": three_states(pcs, self.pc_thresholds_.T),
            "raw_states": self._raw_transform_fn(X),
        }


def _simulate_from_health(rng, health, incident, regions, thresholds, regime_thresholds):
    horizon = len(health)
    comm, compute, energy = health.T
    path_quality = rng.uniform(0.96, 1.04)
    snr = (0.55 + 3.0 * comm) * path_quality
    delivery = 0.22 + 0.75 * comm
    delay_log = 4.0 - 2.9 * comm
    bandwidth = 10 * np.log1p(snr)
    queue = np.zeros(horizon)
    temperature = np.zeros(horizon)
    draw = 1.0 - energy
    for t in range(horizon):
        previous = queue[t - 1] if t else 0.0
        queue[t] = min(1.0, 0.20 * previous + max(0.0, 0.90 - compute[t]))
        carry = temperature[t - 1] if t else draw[0]
        temperature[t] = 0.10 * carry + 0.90 * draw[t]
    reserve = 1.0 - np.cumsum(draw) * 0.0009
    voltage_drop = draw * (1.05 - 0.10 * reserve)
    memory = 0.82 * (1.0 - compute) + 0.18 * queue
    sensors = np.column_stack((
        (snr - 0.55) / 3.0, (delivery - 0.22) / 0.75, (delay_log - 1.1) / 2.9,
        (bandwidth - 10 * np.log1p(0.55)) / (10 * np.log1p(3.55) - 10 * np.log1p(0.55)),
        1 - comm, 1 - compute, memory, compute, np.sqrt(compute), queue / 1.25,
        energy * reserve, energy, draw, temperature, voltage_drop,
    ))
    sensors += rng.normal(0, 0.092, size=sensors.shape)
    sensors = np.clip(sensors, 0.002, 0.998)
    sensors[:, 2] = np.expm1(1.0 + 4.1 * sensors[:, 2])

    coverage = rng.random((horizon, regions)) < ((0.24 + 0.75 * compute) * (0.28 + 0.71 * energy))[:, None]
    recovered_reports = rng.random((horizon, regions)) < delivery[:, None]
    on_time = 0.17 + 0.82 * np.minimum(comm, compute)
    planning = rng.binomial(regions, on_time) / regions
    distribution = rng.binomial(regions, delivery) / regions
    activity = np.column_stack((distribution, coverage.mean(axis=1), planning))
    truth = (coverage & recovered_reports).mean(axis=1)
    return {
        "X_raw": sensors, "activity_rates": activity,
        "A_labels": three_states(activity, thresholds), "C_labels": three_states(truth, thresholds),
        "F_true": truth, "regime_labels": three_states(health, regime_thresholds),
        "t_d": incident.start, "t_r": incident.recovery, "t_0": incident.start - 1,
    }


def make_coupled_dataset(config, rho_cross, n_train=500, n_test=120):
    sim = config["simulation"]
    horizon, regions = int(sim["horizon"]), int(sim["regions"])
    thresholds = tuple(sim["upper_thresholds"])
    reg_th = tuple(sim["regime_thresholds"])

    def build_split(count, split_name, base_seed):
        records = []
        for idx in range(count):
            sc = SCENARIOS[idx % 3]
            rng = np.random.default_rng(base_seed + idx * 17)
            inc = draw_disturbance(rng, horizon, sc)
            stress = inc.stress.copy()
            if rho_cross > 0:
                mean_s = stress.mean(axis=1, keepdims=True)
                w = float(rho_cross * 1.15)
                # Variance-preserving convex blend so disturbance amplitude is unchanged
                scale = float(np.sqrt((1.0 - w) ** 2 + (2.0 * w * (1.0 - w) + w ** 2) / 3.0))
                stress = np.clip(((1.0 - w) * stress + w * mean_s) / scale, 0.0, 0.96)
            background = rng.normal(0, 0.031, size=stress.shape)
            baseline = rng.uniform(0.86, 0.99, size=3)
            health = np.clip(baseline - stress + background, 0.025, 1.0)
            rec = _simulate_from_health(rng, health, inc, regions, thresholds, reg_th)
            rec["traj_id"] = f"{split_name}_{idx:04d}"
            rec["split"] = split_name
            rec["scenario"] = sc
            records.append(rec)
        return records

    train = build_split(n_train, "train", int(config["seed"]) + int(rho_cross * 10000))
    test = build_split(n_test, "test", int(config["seed"]) + 500000 + int(rho_cross * 10000))

    X_all = np.concatenate([r["X_raw"] for r in train], axis=0)
    X_all[:, 2] = np.log1p(np.maximum(X_all[:, 2], 0.0))
    corr = np.abs(np.corrcoef(X_all, rowvar=False))
    cross_vals = [corr[i, j] for i in range(15) for j in range(i + 1, 15) if (i // 5) != (j // 5)]
    return train, test, float(np.max(cross_vals)), float(np.mean(cross_vals))


def _loading_mixing(W_global):
    mixes = []
    for k in range(W_global.shape[0]):
        w2 = W_global[k] ** 2
        shares = [w2[0:5].sum(), w2[5:10].sum(), w2[10:15].sum()]
        mixes.append(1.0 - max(shares) / max(sum(shares), 1e-12))
    return float(np.mean(mixes))


def _eval_top1_diag(model, test, is_global=False, global_dom_sub=None):
    hits, total = 0, 0
    for rec in test:
        curve = model.predict_clg_curve(rec)
        td, tr = int(rec["t_d"]), int(rec["t_r"])
        t_star = td + int(np.argmin(curve[td:tr + 1]))
        gt = rec["regime_labels"][t_star]
        if not np.any(gt == 2):
            continue
        total += 1
        post = model.diagnose(rec, t_star, True)
        top_pc = int(np.argmax(post))
        pred_sub = global_dom_sub[top_pc] if is_global else top_pc
        if gt[pred_sub] == 2:
            hits += 1
    return 100.0 * hits / max(total, 1)


def run_cross_coupling_stress(config):
    rows = []
    for rho in (0.0, 0.3, 0.5):
        train, test, max_r, mean_r = make_coupled_dataset(config, rho)
        pipe = FeaturePipeline(config).fit(train)
        utility = calibrate_utility(train)

        # 1. Raw Full-CPT & Raw Noisy-MAX DBNs
        for key, cls in (("raw_full", RawDBNFull), ("raw_noisymax", RawDBNNoisyMax)):
            m = cls(pipe, config).fit(train)
            m.utility_ = utility
            evs = [evaluate_curve(performance(m.filter_trajectory(rec), utility), rec) for rec in test]
            df = pd.DataFrame(evs)
            rows.append({
                "rho_cross": rho, "max_cross_r": max_r, "mean_cross_r": mean_r,
                "model": key, "free_parameters": m.count_free_parameters(),
                "rmse": float(df["rmse"].mean()), "mae": float(df["mae"].mean()),
                "r_abs_error": float(df["r_abs_error"].mean()),
                "loading_mixing": 0.0, "diag_top1_acc_pct": np.nan,
            })

        # 2. Global PCA + Hybrid CLG-DBN ablation (3 global PCs -> all 3 activities)
        X_tr = np.concatenate([r["X_raw"] for r in train], axis=0).copy()
        X_tr[:, 2] = np.log1p(np.maximum(X_tr[:, 2], 0.0))
        mu_g, sd_g = X_tr.mean(axis=0), np.maximum(X_tr.std(axis=0), 1e-8)
        pca_g = PCA(n_components=3, svd_solver="full").fit((X_tr - mu_g) / sd_g)
        W_glob = pca_g.components_.copy()
        all_gs = ((X_tr - mu_g) / sd_g) @ W_glob.T
        all_f = np.concatenate([r["F_true"] for r in train], axis=0)
        all_c = np.concatenate([r["C_labels"] for r in train], axis=0)
        g_gmms = []
        for k in range(3):
            if np.corrcoef(all_gs[:, k], all_f)[0, 1] < 0:
                W_glob[k] *= -1
                all_gs[:, k] *= -1
            gmm = PureLikelihoodGMM(reg_covar=0.01, max_per_state=6000, seed=(int(config["seed"]) + k) % (2 ** 32))
            g_gmms.append(gmm.fit(all_gs[:, k], all_c))

        dom_sub = [int(np.argmax([np.sum(W_glob[k, 0:5] ** 2), np.sum(W_glob[k, 5:10] ** 2), np.sum(W_glob[k, 10:15] ** 2)])) for k in range(3)]
        mix = _loading_mixing(W_glob)

        def _glob_proj(X, _mu=mu_g, _sd=sd_g, _W=W_glob):
            x = X.copy()
            x[:, 2] = np.log1p(np.maximum(x[:, 2], 0.0))
            sc = ((x - _mu) / _sd) @ _W.T
            return {"g0": sc[:, 0:1], "g1": sc[:, 1:2], "g2": sc[:, 2:3]}

        pipe_g = _CustomPipeline(
            train_ids=require_training(train),
            groups=[{"id": "g0"}, {"id": "g1"}, {"id": "g2"}],
            pca_transform_fn=_glob_proj,
            gmms=g_gmms,
            pc_names=["Global_PC1", "Global_PC2", "Global_PC3"],
            pc_parents=[(0, 1, 2), (0, 1, 2), (0, 1, 2)],
            raw_parents=pipe.parents(raw=True),
            raw_transform_fn=lambda X, _p=pipe: _p.transform({"X_raw": X})["raw_states"],
        )
        m_glob = PCADBNGMM(pipe_g, config).fit(train)
        m_glob.activity_weights_ = calibrate_activity_readout(train, prior_strength=5.0)
        m_glob.utility_ = utility
        m_glob.fit_clg_readout(train, ridge=50.0)
        evs_g = [evaluate_curve(m_glob.predict_clg_curve(rec), rec) for rec in test]
        df_g = pd.DataFrame(evs_g)
        rows.append({
            "rho_cross": rho, "max_cross_r": max_r, "mean_cross_r": mean_r,
            "model": "global_pca_hybrid_clg", "free_parameters": m_glob.count_free_parameters(),
            "rmse": float(df_g["rmse"].mean()), "mae": float(df_g["mae"].mean()),
            "r_abs_error": float(df_g["r_abs_error"].mean()),
            "loading_mixing": mix,
            "diag_top1_acc_pct": _eval_top1_diag(m_glob, test, is_global=True, global_dom_sub=dom_sub),
        })

        # 3. Proposed Grouped Hybrid CLG-DBN (calibrated with the exact same top-level C_labels as Global PCA)
        raw_tr = np.concatenate([r["X_raw"] for r in train], axis=0)
        proj_tr = pipe.pca.transform(raw_tr)
        gp_gmms = [
            PureLikelihoodGMM(reg_covar=0.01, max_per_state=6000, seed=(int(config["seed"]) + k) % (2 ** 32)).fit(
                proj_tr[g["id"]][:, 0], all_c
            )
            for k, g in enumerate(pipe.pca.groups)
        ]
        pipe_gp = _CustomPipeline(
            train_ids=require_training(train),
            groups=pipe.pca.groups,
            pca_transform_fn=pipe.pca.transform,
            gmms=gp_gmms,
            pc_names=pipe.pc_names_,
            pc_parents=pipe.parents(raw=False),
            raw_parents=pipe.parents(raw=True),
            raw_transform_fn=lambda X, _p=pipe: _p.transform({"X_raw": X})["raw_states"],
        )
        m_prop = PCADBNGMM(pipe_gp, config).fit(train)
        m_prop.activity_weights_ = calibrate_activity_readout(train, prior_strength=5.0)
        m_prop.utility_ = utility
        m_prop.fit_clg_readout(train, ridge=50.0)
        evs_p = [evaluate_curve(m_prop.predict_clg_curve(rec), rec) for rec in test]
        df_p = pd.DataFrame(evs_p)
        rows.append({
            "rho_cross": rho, "max_cross_r": max_r, "mean_cross_r": mean_r,
            "model": "hybrid_clg", "free_parameters": m_prop.count_free_parameters(),
            "rmse": float(df_p["rmse"].mean()), "mae": float(df_p["mae"].mean()),
            "r_abs_error": float(df_p["r_abs_error"].mean()),
            "loading_mixing": 0.0,
            "diag_top1_acc_pct": _eval_top1_diag(m_prop, test, is_global=False),
        })

    out_df = pd.DataFrame(rows)
    out_df.to_csv(OUT_DIR / "stress_cross_coupling_n120.csv", index=False)
    print("\n=== Table 8: Cross-Subsystem Coupling Stress Test (Hybrid CLG-DBN) ===")
    print(out_df.to_string(index=False))
    return out_df


def make_multifactor_dataset(config, n_train=500, n_test=120):
    sim = config["simulation"]
    horizon, regions = int(sim["horizon"]), int(sim["regions"])
    thresholds = tuple(sim["upper_thresholds"])
    reg_th = tuple(sim["regime_thresholds"])

    def build_split(count, split_name, base_seed):
        records = []
        for idx in range(count):
            sc = SCENARIOS[idx % 3]
            rng = np.random.default_rng(base_seed + idx * 29)
            inc1 = draw_disturbance(rng, horizon, sc)
            inc2 = draw_disturbance(rng, horizon, SCENARIOS[(idx + 1) % 3])
            stress4 = np.column_stack([inc1.stress[:, 0], inc2.stress[:, 0], inc1.stress[:, 1], inc1.stress[:, 2]])
            bg = rng.normal(0, 0.031, size=(horizon, 4))
            base = rng.uniform(0.86, 0.99, size=4)
            h = np.clip(base - stress4 + bg, 0.025, 1.0)
            h_rf, h_net, h_comp, h_ener = h.T

            pq = rng.uniform(0.96, 1.04)
            snr = (0.55 + 3.0 * h_rf) * pq
            bw = 10 * np.log1p(snr)
            bw_n = (bw - 10 * np.log1p(0.55)) / (10 * np.log1p(3.55) - 10 * np.log1p(0.55))
            p_del = 0.22 + 0.75 * h_net
            queue, temp = np.zeros(horizon), np.zeros(horizon)
            draw = 1.0 - h_ener
            for t in range(horizon):
                queue[t] = min(1.0, 0.20 * (queue[t - 1] if t else 0.0) + max(0.0, 0.90 - h_comp[t]))
                temp[t] = 0.10 * (temp[t - 1] if t else draw[0]) + 0.90 * draw[t]
            res = 1.0 - np.cumsum(draw) * 0.0009
            vdrop = draw * (1.05 - 0.10 * res)
            mem = 0.82 * (1.0 - h_comp) + 0.18 * queue

            sensors = np.column_stack((
                (snr - 0.55) / 3.0, bw_n, np.sqrt(h_rf),
                (p_del - 0.22) / 0.75, 1 - h_net, 1 - h_net,
                1 - h_comp, mem, h_comp, np.sqrt(h_comp), queue / 1.25,
                h_ener * res, h_ener, draw, temp, vdrop,
            ))
            sensors += rng.normal(0, 0.092, size=sensors.shape)
            sensors = np.clip(sensors, 0.002, 0.998)
            sensors[:, 4] = np.expm1(1.0 + 4.1 * sensors[:, 4])

            comm_eff = 0.5 * (h_rf + h_net)
            p_del_eff = 0.22 + 0.75 * comm_eff
            cov = rng.random((horizon, regions)) < ((0.24 + 0.75 * h_comp) * (0.28 + 0.71 * h_ener))[:, None]
            rep = rng.random((horizon, regions)) < p_del_eff[:, None]
            on_time = 0.17 + 0.82 * np.minimum(comm_eff, h_comp)
            act = np.column_stack((
                rng.binomial(regions, p_del_eff) / regions,
                cov.mean(axis=1),
                rng.binomial(regions, on_time) / regions,
            ))
            truth = (cov & rep).mean(axis=1)
            td = min(int(inc1.start), int(inc2.start))
            tr = max(int(inc1.recovery), int(inc2.recovery))
            records.append({
                "traj_id": f"{split_name}_mf_{idx:04d}", "split": split_name, "scenario": sc,
                "X_raw": sensors, "activity_rates": act,
                "A_labels": three_states(act, thresholds), "C_labels": three_states(truth, thresholds),
                "F_true": truth, "regime_labels": three_states(h, reg_th),
                "t_d": td, "t_r": tr, "t_0": td - 1,
            })
        return records

    return (
        build_split(n_train, "train", int(config["seed"]) + 77700),
        build_split(n_test, "test", int(config["seed"]) + 88800),
    )


def run_multifactor_stress(config):
    train, test = make_multifactor_dataset(config)
    groups4 = [
        {"id": "comm_rf", "indices": [0, 1, 2], "anchor": 0},
        {"id": "comm_net", "indices": [3, 4, 5], "anchor": 3},
        {"id": "computing", "indices": [6, 7, 8, 9, 10], "anchor": 8},
        {"id": "energy", "indices": [11, 12, 13, 14, 15], "anchor": 11},
    ]
    dirs16 = np.array([1, 1, 1, 1, -1, -1, -1, -1, 1, 1, -1, 1, 1, -1, -1, -1], dtype=float)
    X_tr = np.concatenate([r["X_raw"] for r in train], axis=0).copy()
    X_tr[:, 4] = np.log1p(np.maximum(X_tr[:, 4], 0.0))
    reg_tr = np.concatenate([r["regime_labels"] for r in train], axis=0)

    scalers, vecs, gmms = {}, {}, []
    for g_idx, g in enumerate(groups4):
        idx = g["indices"]
        Xg = X_tr[:, idx]
        mu, sd = Xg.mean(axis=0), np.maximum(Xg.std(axis=0), 1e-8)
        Z = (Xg - mu) / sd
        w = PCA(n_components=1, svd_solver="full").fit(Z).components_[0].copy()
        if w[idx.index(g["anchor"])] < 0:
            w *= -1
        scalers[g["id"]] = (mu, sd)
        vecs[g["id"]] = w
        sc = Z @ w
        gmm = PureLikelihoodGMM(reg_covar=0.01, max_per_state=6000, seed=(int(config["seed"]) + g_idx) % (2 ** 32))
        gmms.append(gmm.fit(sc, reg_tr[:, g_idx]))

    # Raw 16-sensor hard thresholds for Raw-16 Noisy-MAX
    aligned_tr = X_tr * dirs16
    raw_grp_map = [0, 0, 0, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3]
    raw_centers = np.array([[np.median(aligned_tr[reg_tr[:, raw_grp_map[c]] == s, c]) for s in range(3)] for c in range(16)])
    raw_th = (raw_centers[:, :-1] + raw_centers[:, 1:]) / 2

    def _pca4_proj(X):
        x = X.copy()
        x[:, 4] = np.log1p(np.maximum(x[:, 4], 0.0))
        out = {}
        for g in groups4:
            mu, sd = scalers[g["id"]]
            out[g["id"]] = (((x[:, g["indices"]] - mu) / sd) @ vecs[g["id"]])[:, None]
        return out

    def _raw16_states(X):
        x = X.copy()
        x[:, 4] = np.log1p(np.maximum(x[:, 4], 0.0))
        return three_states(x * dirs16, raw_th.T)

    pipe4 = _CustomPipeline(
        train_ids=require_training(train),
        groups=groups4,
        pca_transform_fn=_pca4_proj,
        gmms=gmms,
        pc_names=["comm_rf_PC1", "comm_net_PC1", "computing_PC1", "energy_PC1"],
        pc_parents=[(0, 1), (2, 3), (0, 1, 2)],
        raw_parents=[tuple(range(0, 6)), tuple(range(6, 16)), tuple(range(0, 11))],
        raw_transform_fn=_raw16_states,
    )
    utility = calibrate_utility(train)

    rows = []
    # 1. Raw-16 Noisy-MAX DBN
    m_nm = RawDBNNoisyMax(pipe4, config).fit(train)
    t0 = perf_counter()
    evs_nm = [evaluate_curve(performance(m_nm.filter_trajectory(rec), utility), rec) for rec in test]
    lat_nm = (perf_counter() - t0) * 1000.0 / (len(test) * len(test[0]["F_true"]))
    df_nm = pd.DataFrame(evs_nm)
    rows.append({
        "model": "raw16_noisymax", "rmse": float(df_nm["rmse"].mean()), "mae": float(df_nm["mae"].mean()),
        "r_abs_error": float(df_nm["r_abs_error"].mean()), "step_latency_ms": lat_nm,
        "free_parameters": m_nm.count_free_parameters(), "raw16_full_params_ref": 1895744, "diag4_top1_acc_pct": np.nan,
    })

    # 2. Split-4 PCA + Hard-Threshold DBN
    m_hd = PCADBNHard(pipe4, config).fit(train)
    t0 = perf_counter()
    evs_hd = [evaluate_curve(performance(m_hd.filter_trajectory(rec), utility), rec) for rec in test]
    lat_hd = (perf_counter() - t0) * 1000.0 / (len(test) * len(test[0]["F_true"]))
    df_hd = pd.DataFrame(evs_hd)
    rows.append({
        "model": "split4_pca_hard", "rmse": float(df_hd["rmse"].mean()), "mae": float(df_hd["mae"].mean()),
        "r_abs_error": float(df_hd["r_abs_error"].mean()), "step_latency_ms": lat_hd,
        "free_parameters": m_hd.count_free_parameters(), "raw16_full_params_ref": 1895744, "diag4_top1_acc_pct": np.nan,
    })

    # 3. Proposed Split-4 Hybrid CLG-DBN
    m_clg = PCADBNGMM(pipe4, config).fit(train)
    m_clg.activity_weights_ = calibrate_activity_readout(train, prior_strength=5.0)
    m_clg.utility_ = utility
    m_clg.fit_clg_readout(train, ridge=50.0)
    t0 = perf_counter()
    evs_clg = [evaluate_curve(m_clg.predict_clg_curve(rec), rec) for rec in test]
    lat_clg = (perf_counter() - t0) * 1000.0 / (len(test) * len(test[0]["F_true"]))
    df_clg = pd.DataFrame(evs_clg)
    top1_4 = _eval_top1_diag(m_clg, test, is_global=False)
    rows.append({
        "model": "split4_hybrid_clg", "rmse": float(df_clg["rmse"].mean()), "mae": float(df_clg["mae"].mean()),
        "r_abs_error": float(df_clg["r_abs_error"].mean()), "step_latency_ms": lat_clg,
        "free_parameters": m_clg.count_free_parameters(), "raw16_full_params_ref": 1895744, "diag4_top1_acc_pct": top1_4,
    })

    out_df = pd.DataFrame(rows)
    out_df.to_csv(OUT_DIR / "stress_multifactor_kg2_n120.csv", index=False)
    print("\n=== Table 9: Multi-Factor Subsystem Scalability (K_PC = 4, Hybrid CLG-DBN) ===")
    print(out_df.to_string(index=False))
    return out_df


@threadpool_limits.wrap(limits=1)
def main():
    config = config_from_cli()
    run_cross_coupling_stress(config)
    run_multifactor_stress(config)


if __name__ == "__main__":
    main()
