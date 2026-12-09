import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.transforms import ScaledTranslation

from src.config import ROOT

RESULTS_MAIN = ROOT / "results" / "main_and_stress"
RESULTS_READOUT = ROOT / "results" / "readout_and_lstm"
FIG_EN = ROOT / "outputs" / "figures"
FIG_EN.mkdir(parents=True, exist_ok=True)

FIVE_MODELS = ("raw_full", "raw_noisymax", "lstm", "pca_hard", "pca_gmm")
MODEL_LABELS_EN = (
    "Raw Full-CPT DBN",
    "Raw Noisy-MAX DBN",
    "LSTM (Direct Regression)",
    "PCA + Hard-Threshold DBN",
    "Proposed (Hybrid CLG-DBN)",
)
MODEL_COLORS = ("#5A7384", "#C27246", "#D49A2A", "#8372AC", "#0E7C7B")
MODEL_STYLES = ("-", "-", "-.", "--", "-")
MODEL_MARKERS = ("o", "s", "^", "D", "o")

DOUBLE_COL_IN = 181.0 / 25.4


def setup_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "stix",
        "axes.unicode_minus": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.75,
        "axes.titleweight": "semibold",
        "figure.constrained_layout.use": True,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 7.6,
        "axes.titlesize": 8.2,
        "axes.labelsize": 7.8,
        "xtick.labelsize": 7.3,
        "ytick.labelsize": 7.3,
        "legend.fontsize": 7.2,
    })


def add_panel_label(fig, ax, letter, dx_pt=-13.0, dy_pt=4.0):
    offset = ScaledTranslation(dx_pt / 72.0, dy_pt / 72.0, fig.dpi_scale_trans)
    ax.text(
        0.0, 1.0, letter,
        transform=ax.transAxes + offset,
        fontsize=9.5, fontweight="bold", va="bottom", ha="left", color="#162731",
    )


def save_both(fig, stem):
    fig.savefig(FIG_EN / f"{stem}.png", dpi=300)
    fig.savefig(FIG_EN / f"{stem}.pdf")
    plt.close(fig)


def draw_comparison_5models(curves_df, by_traj_df):
    setup_style()
    fig, axes = plt.subplots(2, 2, figsize=(DOUBLE_COL_IN, 4.75), sharey=True)
    panels = [
        (axes[0, 0], "a", "T-001", False, "EM Jamming"),
        (axes[0, 1], "b", "T-001", True, "Onset & Trough Zoom (T-001)"),
        (axes[1, 0], "c", "T-002", False, "Node Attrition"),
        (axes[1, 1], "d", "T-003", False, "Staged Rerouting"),
    ]
    for idx, (ax, letter, pid, is_zoom, base_title) in enumerate(panels):
        add_panel_label(fig, ax, letter, dx_pt=-10.0, dy_pt=4.5)
        sub = curves_df.loc[curves_df["paper_id"] == pid].sort_values("t")
        t = sub["t"].to_numpy()
        start, end = int(sub["t_d"].iloc[0]), int(sub["t_r"].iloc[0])
        ax.axvspan(
            start, end, color="#AAB6BC", alpha=0.16, zorder=-2,
            label=r"Assessment window $[t_d, t_r]$" if idx == 0 else None,
        )
        ax.plot(
            t, sub["f_true"].to_numpy(), color="#162731", lw=1.45,
            label=r"Ground truth $F_{\mathrm{true}}(t)$" if idx == 0 else None,
        )
        for model, color, ls, label in zip(FIVE_MODELS, MODEL_COLORS, MODEL_STYLES, MODEL_LABELS_EN):
            lw = 1.55 if model == "pca_gmm" else 0.95
            alpha = 1.0 if model == "pca_gmm" else 0.85
            ax.plot(
                t, sub[model].to_numpy(), color=color, lw=lw, ls=ls, alpha=alpha,
                label=label if idx == 0 else None,
                zorder=4 if model == "pca_gmm" else 2,
            )
        if is_zoom:
            ax.set_xlim(max(0, start - 1), min(len(t) - 1, start + 10))
            title = base_title
        else:
            ax.set_xlim(0, len(t) - 1)
            row = by_traj_df.loc[by_traj_df["paper_id"] == pid].iloc[0]
            title = rf"{base_title} ({pid}: $\mathrm{{RMSE}}={row['rmse']:.4f}$, $R={row['r']:.4f}$)"
        ax.set(xlabel=r"Time step $t$", ylim=(0.0, 1.02), title=title)
        ax.title.set_fontsize(7.3)
        if idx in (0, 2):
            ax.set_ylabel(r"Swarm Performance $F(t)$")
        ax.grid(axis="y", ls=":", alpha=0.45, color="#C8D2D8")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="outside upper center", ncol=4,
        frameon=False, handlelength=2.1, columnspacing=1.2,
    )
    save_both(fig, "fig_comparison_5models_en")


def draw_sensitivity_5models(sens_df, oracle_rmse):
    setup_style()
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_COL_IN, 2.95))
    ks = sorted(sens_df["k"].unique().tolist())
    specs = [
        (axes[0], "a", "rmse_mean", "rmse_std", "Performance Tracking RMSE", "Tracking RMSE vs. Sample Size"),
        (axes[1], "b", "r_abs_error_mean", "r_abs_error_std", r"Integral Resilience Error $|\Delta R|$", "Resilience Error vs. Sample Size"),
    ]
    for ax_idx, (ax, letter, m_col, s_col, ylabel, title) in enumerate(specs):
        add_panel_label(fig, ax, letter, dx_pt=-13.0, dy_pt=4.0)
        for model, color, ls, marker, label in zip(
            FIVE_MODELS, MODEL_COLORS, MODEL_STYLES, MODEL_MARKERS, MODEL_LABELS_EN
        ):
            sub = sens_df[sens_df["model"] == model].sort_values("k")
            mean = sub[m_col].to_numpy()
            std = sub[s_col].to_numpy()
            lw = 1.65 if model == "pca_gmm" else 1.05
            ax.plot(
                ks, mean, color=color, ls=ls, marker=marker, ms=4.2, lw=lw,
                label=label if ax_idx == 0 else None,
                zorder=4 if model == "pca_gmm" else 2,
            )
            ax.fill_between(ks, mean - std, mean + std, color=color, alpha=0.14, lw=0)
        if ax_idx == 0:
            ax.axhline(
                oracle_rmse, color="#475569", ls=":", lw=1.0,
                label=rf"3-State Quantization Lower Bound ({oracle_rmse:.4f})",
            )
        ax.set(
            xlabel=r"Training Trajectories $K$",
            ylabel=ylabel,
            title=title,
            xticks=ks,
        )
        ax.grid(axis="y", ls=":", alpha=0.45, color="#C8D2D8")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="outside upper center", ncol=3,
        frameon=False, handlelength=2.1, columnspacing=1.2,
    )
    save_both(fig, "fig_sensitivity_5models_en")


def draw_missing_telemetry(by_traj_df, summary_df):
    setup_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(DOUBLE_COL_IN, 3.05), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel a: distribution comparison
    add_panel_label(fig, ax1, "a", dx_pt=-22.0, dy_pt=5.0)
    win = by_traj_df[by_traj_df["mode"] == "window"].copy()
    pos_fwd = win["pos_fwd_s2"].to_numpy()
    pos_inv = win["pos_inv_s2"].to_numpy()
    neg_fwd = win["neg_fwd_s2"].to_numpy()
    neg_inv = win["neg_inv_s2"].to_numpy()
    clean_mask = ~(win["other_has_s1"].astype(bool).to_numpy())

    rng = np.random.default_rng(42)
    positions = [0.0, 1.0, 2.3, 3.3]
    bp = ax1.boxplot(
        [pos_fwd, pos_inv, neg_fwd, neg_inv],
        positions=positions, widths=0.46, patch_artist=True, showfliers=False,
        medianprops={"color": "#162731", "lw": 1.3},
        whiskerprops={"color": "#64748B", "lw": 0.9},
        capprops={"color": "#64748B", "lw": 0.9},
    )
    box_colors = ["#CBD5E1", "#99D5D3", "#CBD5E1", "#CBD5E1"]
    for patch, fc in zip(bp["boxes"], box_colors):
        patch.set_facecolor(fc)
        patch.set_edgecolor("#475569")
        patch.set_alpha(0.55)

    ax1.scatter(positions[0] + rng.uniform(-0.14, 0.14, len(pos_fwd)), pos_fwd, s=11, color="#64748B", alpha=0.55, zorder=3)
    ax1.scatter(positions[1] + rng.uniform(-0.14, 0.14, clean_mask.sum()), pos_inv[clean_mask], s=14, color="#0E7C7B", alpha=0.82, zorder=4, label=f"Others normal $S_0$ ($n={clean_mask.sum()}$)")
    ax1.scatter(positions[1] + rng.uniform(-0.14, 0.14, (~clean_mask).sum()), pos_inv[~clean_mask], s=16, marker="^", color="#D49A2A", alpha=0.88, zorder=4, label=f"Another degraded $S_1$ ($n={(~clean_mask).sum()}$)")
    ax1.scatter(positions[2] + rng.uniform(-0.14, 0.14, len(neg_fwd)), neg_fwd, s=11, color="#64748B", alpha=0.55, zorder=3)
    ax1.scatter(positions[3] + rng.uniform(-0.14, 0.14, len(neg_inv)), neg_inv, s=11, color="#5A7384", alpha=0.65, zorder=3)

    for pos, arr in zip(positions, [pos_fwd, pos_inv, neg_fwd, neg_inv]):
        ax1.scatter([pos], [arr.mean()], marker="D", s=34, color="#162731", zorder=5)

    ax1.axhline(0.50, color="#64748B", ls="--", lw=0.9)
    ax1.axvline(1.65, color="#CBD5E1", ls=":", lw=1.0)

    srow = summary_df[(summary_df["mode"] == "window") & (summary_df["metric"] == "failure_S2")].iloc[0]
    n_pos, n_neg = int(srow["n_pos"]), int(srow["n_neg"])
    if len(win) != n_pos or len(win) != n_neg:
        raise ValueError("Paired mask counts disagree with the diagnosis summary")
    ax1.text(0.5, 1.09, f"Damaged Unmonitored\n($n={n_pos}$)", ha="center", va="center", fontsize=6.9, fontweight="semibold", color="#0E7C7B")
    ax1.text(2.8, 1.09, f"Non-failed Control\n($n={n_neg}$)", ha="center", va="center", fontsize=6.9, fontweight="semibold", color="#475569")
    ax1.text(
        2.8, 0.72,
        f"Inverse Discrimination\nROC-AUC: {srow['roc_auc_fwd']:.4f} → {srow['roc_auc_inv']:.4f}\n"
        f"Control FP (≥0.50): {int(srow['inv_fp_050'])}/{n_neg}\nWilcoxon p = {srow['wilcoxon_p']:.2e}",
        ha="center", va="center", fontsize=6.7,
        bbox={"boxstyle": "round,pad=0.35", "fc": "#F8FAFC", "ec": "#94A3B8", "lw": 0.75},
    )
    ax1.set(
        xticks=positions,
        xticklabels=["Forward\nOnly", "Inverse\n($C=S_2$)", "Forward\nOnly", "Inverse\n($C=S_2$)"],
        ylabel=r"Unmonitored Failure Posterior $P(Z_{\mathrm{miss}}=S_2)$",
        ylim=(-0.03, 1.22),
        title="Missing-Telemetry Inverse Localization",
    )
    ax1.legend(loc="upper left", bbox_to_anchor=(0.01, 0.90), frameon=False, fontsize=6.5)
    ax1.grid(axis="y", ls=":", alpha=0.45, color="#C8D2D8")

    # Panel b: representative cases T-001 and T-011
    add_panel_label(fig, ax2, "b", dx_pt=-13.0, dy_pt=4.0)
    t1 = win[win["paper_id"] == "T-001"].iloc[0]
    t11 = win[win["paper_id"] == "T-011"].iloc[0]
    short = {"communication": "Comm", "computing": "Comp", "energy": "Energy"}
    t1_fail, t1_ctrl = short[t1["failed_subsystem"]], short[t1["control_subsystem"]]
    t11_fail, t11_ctrl = short[t11["failed_subsystem"]], short[t11["control_subsystem"]]
    labels = [
        f"T-001: Mask Damaged {t1_fail}\n(True: {t1_fail} $S_2$)",
        f"T-001: Mask Healthy {t1_ctrl}\n(Control: {t1_fail} Observed)",
        f"T-011: Mask Damaged {t11_fail}\n(True: {t11_fail} $S_2$)",
        f"T-011: Mask Healthy {t11_ctrl}\n(Control: {t11_fail} Observed)",
    ]
    fwd_vals = [t1["pos_fwd_s2"], t1["neg_fwd_s2"], t11["pos_fwd_s2"], t11["neg_fwd_s2"]]
    inv_s2 = [t1["pos_inv_s2"], t1["neg_inv_s2"], t11["pos_inv_s2"], t11["neg_inv_s2"]]
    inv_abn = [t1["pos_inv_abn"], t1["neg_inv_abn"], t11["pos_inv_abn"], t11["neg_inv_abn"]]

    y = np.arange(len(labels))[::-1]
    h = 0.24
    ax2.barh(y + h, fwd_vals, height=h, color="#94A3B8", label=r"Forward only $P(S_2)$")
    ax2.barh(y, inv_s2, height=h, color="#0E7C7B", label=r"Inverse $P(S_2 \mid C=S_2)$")
    ax2.barh(y - h, inv_abn, height=h, color="#C27246", label=r"Inverse $P(S_1 \cup S_2 \mid C=S_2)$")

    for yi, fv, iv, av in zip(y, fwd_vals, inv_s2, inv_abn):
        ax2.text(fv + 0.015, yi + h, f"{fv:.3f}", va="center", fontsize=6.5, color="#475569")
        ax2.text(iv + 0.015, yi, f"{iv:.3f}", va="center", fontsize=6.5, fontweight="semibold", color="#0E7C7B")
        ax2.text(av + 0.015, yi - h, f"{av:.3f}", va="center", fontsize=6.5, color="#9A3412")

    ax2.axvline(0.50, color="#64748B", ls="--", lw=0.9)
    ax2.set(
        yticks=y,
        yticklabels=labels,
        xlim=(0.0, 1.12),
        xlabel="Unmonitored Subsystem Posterior Probability",
        title="Representative Explaining-Away Cases",
    )
    ax2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=6.4)
    ax2.grid(axis="x", ls=":", alpha=0.45, color="#C8D2D8")

    save_both(fig, "fig_missing_telemetry_inverse_en")


def draw_fig01_architecture_en():
    """Clean 2-zone Hybrid CLG-DBN architecture schematic:
    (a) subsystem-bounded grouping & 1D-GMM encoding;
    (b) dual-path 2TBN + parallel 1D Kalman + switching CLG & inverse diagnosis.
    """
    from matplotlib.patches import Circle

    setup_style()
    plt.rcParams["figure.constrained_layout.use"] = False

    INK = "#16202A"
    MUTED_BORDER = "#CBD5E1"
    BG_SOFT = "#F8FAFC"
    C_COMM, C_COMM_BG = "#0E7490", "#ECFEFF"
    C_COMP, C_COMP_BG = "#4F46E5", "#EEF2FF"
    C_ENER, C_ENER_BG = "#C2410C", "#FFF7ED"
    C_ACT, C_ACT_BG = "#6D28D9", "#F5F3FF"
    C_CAP, C_CAP_BG = "#B45309", "#FFFBEB"
    C_CLG, C_CLG_BG = "#0F766E", "#F0FDFA"
    C_INV, C_INV_BG = "#BE123C", "#FFF1F2"

    def add_box(ax, x, y, w, h, fc="white", ec=MUTED_BORDER, lw=1.0, ls="-", r=0.12, zorder=2):
        patch = FancyBboxPatch(
            (x, y), w, h,
            boxstyle=f"round,pad=0.0,rounding_size={r}",
            facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder,
        )
        ax.add_patch(patch)
        return patch

    def add_arrow(ax, p1, p2, color=INK, lw=1.05, ls="-", rad=0.0, ms=8.5, zorder=5):
        arr = FancyArrowPatch(
            p1, p2, arrowstyle="-|>", mutation_scale=ms,
            linewidth=lw, linestyle=ls, color=color,
            connectionstyle=f"arc3,rad={rad}",
            shrinkA=0, shrinkB=0, zorder=zorder,
        )
        ax.add_patch(arr)
        return arr

    def draw_uav_icon(ax, cx, cy, scale=0.095, color=INK, zorder=6):
        s = scale
        ax.plot([cx - s, cx + s], [cy - s * 0.7, cy + s * 0.7], color=color, lw=0.95, zorder=zorder)
        ax.plot([cx - s, cx + s], [cy + s * 0.7, cy - s * 0.7], color=color, lw=0.95, zorder=zorder)
        for dx in (-s, s):
            for dy in (-s * 0.7, s * 0.7):
                ax.add_patch(Circle((cx + dx, cy + dy), s * 0.32, fc="white", ec=color, lw=0.8, zorder=zorder + 1))
        ax.add_patch(Circle((cx, cy), s * 0.30, fc=color, ec=color, lw=0.5, zorder=zorder + 2))

    fig, ax = plt.subplots(figsize=(13.2, 5.75), dpi=350)
    ax.set_xlim(0.0, 13.4)
    ax.set_ylim(0.0, 5.95)
    ax.axis("off")

    Y_BOT, Y_TOP = 0.60, 5.48
    H_ZONE = Y_TOP - Y_BOT

    # Two panoramic zones (a) and (b)
    add_box(ax, 0.15, Y_BOT, 3.95, H_ZONE, fc=BG_SOFT, ec=MUTED_BORDER, lw=0.95, r=0.16, zorder=1)
    ax.text(0.25, 5.63, "a", fontsize=11.5, fontweight="bold", color=INK, va="bottom")
    ax.text(0.47, 5.64, "Subsystem-Bounded Grouping & 1D-GMM Encoding", fontsize=8.8, fontweight="bold", color=INK, va="bottom")

    add_box(ax, 4.45, Y_BOT, 8.80, H_ZONE, fc=BG_SOFT, ec=MUTED_BORDER, lw=0.95, r=0.16, zorder=1)
    ax.text(4.55, 5.63, "b", fontsize=11.5, fontweight="bold", color=INK, va="bottom")
    ax.text(4.77, 5.64, "Dual-Path Hybrid CLG-DBN Architecture (2TBN + 1D Kalman + Switching CLG)",
            fontsize=8.8, fontweight="bold", color=INK, va="bottom")

    # Zone (a): UAV swarm banner + 3 general subsystem cards + missing badge
    add_box(ax, 0.32, 4.64, 3.61, 0.70, fc="white", ec="#CBD5E1", lw=0.85, r=0.10, zorder=2)
    uav_pts = [(0.72, 5.08), (1.16, 4.88), (1.58, 5.12), (2.00, 4.88), (2.42, 5.06)]
    for i_u in range(len(uav_pts)):
        for j_u in range(i_u + 1, len(uav_pts)):
            if abs(uav_pts[i_u][0] - uav_pts[j_u][0]) < 0.88:
                ax.plot([uav_pts[i_u][0], uav_pts[j_u][0]], [uav_pts[i_u][1], uav_pts[j_u][1]],
                        color="#94A3B8", lw=0.65, ls=":", zorder=3)
    for k_u, (ux, uy) in enumerate(uav_pts):
        draw_uav_icon(ax, ux, uy, scale=0.095, color=(C_INV if k_u == 1 else C_COMM), zorder=5)
    ax.text(2.68, 5.09, "UAV Swarm", fontsize=7.8, fontweight="bold", color=INK, va="center")
    ax.text(2.68, 4.86, "Physical subsystems\n$g \\in \\{1, \\dots, G\\}$", fontsize=6.6, color="#334155", va="center", linespacing=1.18)

    subsystems = [
        ("Communication Subsystem", C_COMM, C_COMM_BG, 3.52, r"$\mathbf{x}_1(t)$", r"$\mathbf{Z}_1(t)$", r"$\boldsymbol{\lambda}_1(t)$"),
        ("Computing & Sensing Subsystem", C_COMP, C_COMP_BG, 2.42, r"$\mathbf{x}_2(t)$", r"$\mathbf{Z}_2(t)$", r"$\boldsymbol{\lambda}_2(t)$"),
        ("Energy & Platform Subsystem", C_ENER, C_ENER_BG, 1.32, r"$\mathbf{x}_3(t)$", r"$\mathbf{Z}_3(t)$", r"$\boldsymbol{\lambda}_3(t)$"),
    ]
    card_h = 0.94
    for title, col, bg, y0, x_lbl, z_lbl, lam_lbl in subsystems:
        add_box(ax, 0.32, y0, 3.61, card_h, fc="white", ec=col, lw=1.0, r=0.10, zorder=2)
        add_box(ax, 0.32, y0, 0.08, card_h, fc=col, ec=col, lw=0.2, r=0.03, zorder=3)
        ax.text(0.50, y0 + card_h - 0.16, title, fontsize=7.3, fontweight="bold", color=INK, va="center", zorder=4)
        by, bh = y0 + 0.13, 0.50
        add_box(ax, 0.50, by, 0.92, bh, fc="#F8FAFC", ec="#94A3B8", lw=0.8, r=0.07, zorder=3)
        ax.text(0.96, by + 0.34, "Telemetry", fontsize=6.5, fontweight="bold", color=INK, ha="center", va="center", zorder=4)
        ax.text(0.96, by + 0.14, x_lbl, fontsize=6.8, color=col, ha="center", va="center", zorder=4)
        add_arrow(ax, (1.44, by + bh / 2), (1.66, by + bh / 2), color=col, lw=0.95, ms=7.2)
        add_box(ax, 1.68, by, 0.96, bh, fc=bg, ec=col, lw=0.85, r=0.07, zorder=3)
        ax.text(2.16, by + 0.34, "Grouped PCA", fontsize=6.4, fontweight="bold", color=INK, ha="center", va="center", zorder=4)
        ax.text(2.16, by + 0.14, f"{z_lbl} (Sec. 3.1)", fontsize=6.1, color="#334155", ha="center", va="center", zorder=4)
        add_arrow(ax, (2.66, by + bh / 2), (2.88, by + bh / 2), color=col, lw=0.95, ms=7.2)
        add_box(ax, 2.90, by, 0.90, bh, fc="white", ec=col, lw=0.85, ls=":", r=0.07, zorder=3)
        ax.text(3.35, by + 0.34, "1D-GMM", fontsize=6.5, fontweight="bold", color=INK, ha="center", va="center", zorder=4)
        ax.text(3.35, by + 0.14, lam_lbl, fontsize=6.8, color=col, ha="center", va="center", zorder=4)

    add_box(ax, 0.32, 0.75, 3.61, 0.42, fc=C_INV_BG, ec="#FDA4AF", lw=0.85, ls="--", r=0.08, zorder=2)
    ax.text(2.125, 0.96, r"Missing channel $g$  $\rightarrow$  $\boldsymbol{\lambda}_g(t) = [1/3, 1/3, 1/3]^\top$",
            fontsize=6.7, color=C_INV, ha="center", va="center", fontweight="bold", zorder=4)

    # Zone (b): Discrete 2TBN + Parallel 1D Kalman + Symbolic Output Blocks
    s_y0, s_h = 2.16, 3.18
    add_box(ax, 4.62, s_y0, 2.66, s_h, fc="white", ec="#94A3B8", lw=0.85, ls="--", r=0.12, zorder=2)
    add_box(ax, 7.62, s_y0, 2.66, s_h, fc="white", ec="#64748B", lw=1.0, ls="--", r=0.12, zorder=2)
    ax.text(5.95, s_y0 + s_h - 0.16, r"Time Slice $t - 1$", fontsize=7.6, fontweight="bold", color=INK, ha="center", va="center", zorder=4)
    ax.text(8.95, s_y0 + s_h - 0.16, r"Time Slice $t$  (Exact Filtering)", fontsize=7.6, fontweight="bold", color=INK, ha="center", va="center", zorder=4)

    nw_c, nh_c = 1.28, 0.42
    nw_a, nh_a = 0.74, 0.44
    nw_z, nh_z = 0.74, 0.44
    y_c, y_a, y_z, y_lam = 4.60, 3.64, 2.72, 2.24
    slice_xs = [5.95, 8.95]
    sub_offsets = [-0.84, 0.0, 0.84]
    z_styles = [(C_COMM, C_COMM_BG), (C_COMP, C_COMP_BG), (C_ENER, C_ENER_BG)]
    a_labels_t0 = [(r"$A_1(t\!-\!1)$", "Info Dist."), (r"$A_2(t\!-\!1)$", "Awareness"), (r"$A_3(t\!-\!1)$", "Planning")]
    a_labels_t1 = [(r"$A_1(t)$", "Info Dist."), (r"$A_2(t)$", "Awareness"), (r"$A_3(t)$", "Planning")]
    z_labels = [(r"$Z_{1,1}^{(d)}$", "Comm"), (r"$Z_{2,1}^{(d)}$", "Comp"), (r"$Z_{3,1}^{(d)}$", "Energy")]

    for s_idx, sx in enumerate(slice_xs):
        add_box(ax, sx - nw_c / 2, y_c, nw_c, nh_c, fc=C_CAP_BG, ec=C_CAP, lw=1.05, r=0.09, zorder=3)
        c_txt = r"$C(t-1)$" if s_idx == 0 else r"$C(t)$"
        ax.text(sx, y_c + nh_c / 2, f"{c_txt}  Capability", fontsize=7.1, fontweight="bold", color=INK, ha="center", va="center", zorder=4)
        a_lbls = a_labels_t0 if s_idx == 0 else a_labels_t1
        for m, dx in enumerate(sub_offsets):
            ax_x = sx + dx
            add_box(ax, ax_x - nw_a / 2, y_a, nw_a, nh_a, fc=C_ACT_BG, ec=C_ACT, lw=0.95, r=0.08, zorder=3)
            ax.text(ax_x, y_a + 0.29, a_lbls[m][0], fontsize=6.6, fontweight="bold", color=INK, ha="center", va="center", zorder=4)
            ax.text(ax_x, y_a + 0.12, a_lbls[m][1], fontsize=6.0, color="#334155", ha="center", va="center", zorder=4)
            add_arrow(ax, (ax_x, y_a + nh_a), (sx + (m - 1) * 0.34, y_c), color=INK, lw=0.95, ms=7.2)
        for j, dx in enumerate(sub_offsets):
            zx = sx + dx
            col, bg = z_styles[j]
            add_box(ax, zx - nw_z / 2, y_z, nw_z, nh_z, fc=bg, ec=col, lw=1.0, r=0.08, zorder=3)
            ax.text(zx, y_z + 0.29, z_labels[j][0], fontsize=6.8, fontweight="bold", color=INK, ha="center", va="center", zorder=4)
            ax.text(zx, y_z + 0.12, z_labels[j][1], fontsize=6.0, color="#334155", ha="center", va="center", zorder=4)
            add_box(ax, zx - 0.25, y_lam, 0.50, 0.26, fc="white", ec=col, lw=0.85, ls=":", r=0.06, zorder=3)
            ax.text(zx, y_lam + 0.13, rf"$\boldsymbol{{\lambda}}_{j+1}$", fontsize=6.8, color=col, ha="center", va="center", zorder=4)
            add_arrow(ax, (zx, y_lam + 0.26), (zx, y_z), color=col, lw=0.95, ls=":", ms=6.8)
        for zi, ai in ((0, 0), (0, 2), (1, 1), (1, 2), (2, 1)):
            x1 = sx + sub_offsets[zi] + (0.14 if ai > zi else (-0.14 if ai < zi else 0.0))
            x2 = sx + sub_offsets[ai] + (-0.14 if ai > zi else (0.14 if ai < zi else 0.0))
            add_arrow(ax, (x1, y_z + nh_z), (x2, y_a), color=INK, lw=0.90, ms=7.0)

    add_arrow(ax, (slice_xs[0] + nw_c / 2, y_c + nh_c / 2), (slice_xs[1] - nw_c / 2, y_c + nh_c / 2),
              color=C_CLG, lw=1.15, ls="--", rad=0.0, ms=8.0)
    for m, (dx, rad) in enumerate(zip(sub_offsets, (-0.16, -0.14, -0.11))):
        add_arrow(ax, (slice_xs[0] + dx, y_a + nh_a), (slice_xs[1] + dx, y_a + nh_a),
                  color=C_ACT, lw=0.85, ls="--", rad=rad, ms=6.8)
    for j, (dx, rad) in enumerate(zip(sub_offsets, (0.14, 0.11, 0.09))):
        add_arrow(ax, (slice_xs[0] + dx, y_z + 0.06), (slice_xs[1] + dx, y_z + 0.06),
                  color=z_styles[j][0], lw=0.85, ls="--", rad=rad, ms=6.8)

    kf_y0, kf_h = 0.75, 1.24
    add_box(ax, 4.62, kf_y0, 5.66, kf_h, fc=C_CLG_BG, ec=C_CLG, lw=1.25, r=0.12, zorder=2)
    ax.text(4.78, kf_y0 + kf_h - 0.19, "Parallel Continuous Branch: Causal 1D Kalman Filtering  (Sec. 3.4)",
            fontsize=7.4, fontweight="bold", color=C_CLG, va="center", zorder=4)
    for k_title, k_eq, col, kx in (
        ("Comm 1D-KF", r"$Z_{1,1}(t) \!\rightarrow\! \hat{z}_1(t)$", C_COMM, 4.80),
        ("Comp 1D-KF", r"$Z_{2,1}(t) \!\rightarrow\! \hat{z}_2(t)$", C_COMP, 6.62),
        ("Energy 1D-KF", r"$Z_{3,1}(t) \!\rightarrow\! \hat{z}_3(t)$", C_ENER, 8.44),
    ):
        add_box(ax, kx, kf_y0 + 0.16, 1.64, 0.68, fc="white", ec=col, lw=0.95, r=0.08, zorder=3)
        ax.text(kx + 0.82, kf_y0 + 0.62, k_title, fontsize=7.0, fontweight="bold", color=INK, ha="center", va="center", zorder=4)
        ax.text(kx + 0.82, kf_y0 + 0.34, k_eq, fontsize=6.9, color=col, ha="center", va="center", zorder=4)

    rx, rw = 10.76, 2.32
    add_box(ax, rx, 3.06, rw, 2.28, fc="white", ec=C_CLG, lw=1.15, r=0.12, zorder=2)
    add_box(ax, rx, 4.92, rw, 0.42, fc=C_CLG_BG, ec=C_CLG, lw=0.85, r=0.10, zorder=3)
    ax.text(rx + rw / 2, 5.13, "Switching CLG Readout", fontsize=7.5, fontweight="bold", color=C_CLG, ha="center", va="center", zorder=4)
    add_box(ax, rx + 0.14, 4.02, rw - 0.28, 0.74, fc="#F8FAFC", ec="#CBD5E1", lw=0.75, r=0.08, zorder=3)
    ax.text(rx + rw / 2, 4.54, "Regime-Gated Fusion (Eq. 10)", fontsize=6.7, fontweight="bold", color=INK, ha="center", va="center", zorder=4)
    ax.text(rx + rw / 2, 4.24, r"$\sum_{\mathbf{a}} P(\mathbf{A}\!=\!\mathbf{a}\!\mid\!\mathbf{E})(\beta_{\mathbf{a},0}\!+\!\boldsymbol{\beta}_{\mathbf{a}}^\top\hat{\mathbf{z}}(t))$",
            fontsize=6.4, color=INK, ha="center", va="center", zorder=4)
    add_arrow(ax, (rx + rw / 2, 4.02), (rx + rw / 2, 3.80), color=C_CLG, lw=1.0, ms=7.2)
    add_box(ax, rx + 0.14, 3.20, rw - 0.28, 0.58, fc=C_CLG_BG, ec=C_CLG, lw=0.85, r=0.08, zorder=3)
    ax.text(rx + rw / 2, 3.60, r"Performance $F(t)$ & Resilience $R$", fontsize=6.6, fontweight="bold", color=INK, ha="center", va="center", zorder=4)
    ax.text(rx + rw / 2, 3.36, r"Trapezoidal integral on $[t_d, t_r]$ (Eq. 11)", fontsize=6.0, color="#334155", ha="center", va="center", zorder=4)

    add_box(ax, rx, 0.75, rw, 1.94, fc="white", ec=C_INV, lw=1.1, r=0.12, zorder=2)
    add_box(ax, rx, 2.27, rw, 0.42, fc=C_INV_BG, ec=C_INV, lw=0.85, r=0.10, zorder=3)
    ax.text(rx + rw / 2, 2.48, "Inverse Fault Localization", fontsize=7.4, fontweight="bold", color=C_INV, ha="center", va="center", zorder=4)
    ax.text(rx + rw / 2, 1.98, r"Condition on trough $t^*$ & $C(t^*)=S_2$", fontsize=6.6, fontweight="bold", color=INK, ha="center", va="center", zorder=4)
    add_box(ax, rx + 0.14, 1.32, rw - 0.28, 0.48, fc=C_INV_BG, ec="#FDA4AF", lw=0.8, r=0.07, zorder=3)
    ax.text(rx + rw / 2, 1.56, r"$P(Z_{g,i}^{(d)}(t^*)=S_2 \mid \mathbf{E}(0:t^*),\, C(t^*)=S_2)$",
            fontsize=6.2, color=INK, ha="center", va="center", zorder=4)
    ax.text(rx + rw / 2, 1.00, "Explaining-away subsystem ranking\n& concurrent fault detection (> 0.50)",
            fontsize=6.2, color="#334155", ha="center", va="center", linespacing=1.25, zorder=4)

    add_arrow(ax, (4.10, 3.10), (4.60, 3.10), color=INK, lw=1.35, ms=9.0)
    ax.text(4.32, 3.24, r"$\boldsymbol{\lambda}(t)$", fontsize=6.9, fontweight="bold", color=INK,
            ha="center", va="bottom", bbox=dict(boxstyle="round,pad=0.06", fc="white", ec="none"), zorder=6)
    add_arrow(ax, (4.10, 1.38), (4.60, 1.38), color=C_CLG, lw=1.35, ms=9.0)
    ax.text(4.32, 1.52, r"$\mathbf{Z}(t)$", fontsize=6.9, fontweight="bold", color=C_CLG,
            ha="center", va="bottom", bbox=dict(boxstyle="round,pad=0.06", fc="white", ec="none"), zorder=6)
    add_arrow(ax, (10.28, 4.38), (10.76, 4.38), color=C_ACT, lw=1.3, ms=8.5)
    ax.text(10.52, 4.52, r"$P(\mathbf{A}\!\mid\!\mathbf{E})$", fontsize=6.4, fontweight="bold", color=C_ACT,
            ha="center", va="bottom", bbox=dict(boxstyle="round,pad=0.05", fc=BG_SOFT, ec="none"), zorder=6)
    ax.plot([10.28, 10.52, 10.52], [1.38, 1.38, 3.60], color=C_CLG, lw=1.3, zorder=5)
    add_arrow(ax, (10.52, 3.60), (10.76, 3.60), color=C_CLG, lw=1.3, ms=8.5)
    ax.text(10.52, 2.55, r"$\hat{\mathbf{z}}(t)$", fontsize=6.8, fontweight="bold", color=C_CLG,
            ha="center", va="center", bbox=dict(boxstyle="round,pad=0.12", fc=BG_SOFT, ec="none"), zorder=6)
    add_arrow(ax, (rx + rw / 2, 3.06), (rx + rw / 2, 2.69), color=C_INV, lw=1.25, ls="--", ms=8.5)
    ax.text(rx + rw / 2 + 0.08, 2.88, r"trough $t^*$", fontsize=6.4, fontweight="bold", color=C_INV, ha="left", va="center")

    add_box(ax, 0.15, 0.08, 13.10, 0.38, fc="#F8FAFC", ec=MUTED_BORDER, lw=0.8, r=0.08, zorder=2)
    for lx, col, ls, lw, txt in (
        (0.45, INK, "-", 1.2, "Intra-slice causal / data flow"),
        (3.35, C_CLG, "--", 1.2, "Inter-slice Markov arc"),
        (5.85, C_COMM, ":", 1.2, "Pure-likelihood virtual evidence"),
        (8.80, C_CLG, "-", 2.0, "Continuous 1D Kalman + CLG path"),
        (11.55, C_INV, "--", 1.2, "Inverse diagnosis"),
    ):
        ax.plot([lx, lx + 0.40], [0.27, 0.27], color=col, ls=ls, lw=lw, zorder=4)
        ax.text(lx + 0.48, 0.27, txt, fontsize=6.8, color=INK, va="center", zorder=4)

    fig.subplots_adjust(left=0.005, right=0.995, top=0.99, bottom=0.01)
    save_both(fig, "fig01_architecture")
    plt.rcParams["figure.constrained_layout.use"] = True


def main():
    curves_df = pd.read_csv(RESULTS_READOUT / "featured3_curves_a27.csv")
    lstm_feat = pd.read_csv(RESULTS_READOUT / "lstm_direct_featured3.csv")
    curves_df = curves_df.merge(
        lstm_feat.rename(columns={"lstm_direct": "lstm"}),
        on=["paper_id", "t"], how="left", validate="one_to_one",
    )

    a27_traj = pd.read_csv(RESULTS_READOUT / "a27_k500_by_traj.csv")

    sens_df = pd.read_csv(RESULTS_MAIN / "small_sample_n120_summary.csv")
    a27_sens = pd.read_csv(RESULTS_READOUT / "a27_small_sample.csv")
    lstm_sens = pd.read_csv(RESULTS_READOUT / "lstm_direct_small_sample.csv")
    lstm_sens["model"] = "lstm"
    sens_df = pd.concat([sens_df, a27_sens, lstm_sens], ignore_index=True)

    meta = json.loads((RESULTS_MAIN / "benchmark_meta.json").read_text(encoding="utf-8"))
    miss_traj = pd.read_csv(RESULTS_MAIN / "diagnosis_missing_telemetry_by_traj.csv")
    miss_sum = pd.read_csv(RESULTS_MAIN / "diagnosis_missing_telemetry_summary.csv")

    draw_fig01_architecture_en()
    draw_comparison_5models(curves_df, a27_traj)
    draw_sensitivity_5models(sens_df, float(meta["discrete_3state_oracle_rmse"]))
    draw_missing_telemetry(miss_traj, miss_sum)
    print("Saved Figures 1, 4, 5 and 6 in", FIG_EN)


if __name__ == "__main__":
    main()
