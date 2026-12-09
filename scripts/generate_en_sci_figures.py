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
    "Proposed (PCA-GMM-DBN)",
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
    labels = [
        "T-001: Mask Damaged Comm\n(True: Comm $S_2$)",
        "T-001: Mask Healthy Comp\n(Control: Comm Observed)",
        "T-011: Mask Damaged Comp\n(True: Comp $S_2$)",
        "T-011: Mask Healthy Comm\n(Control: Comp Observed)",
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
    """Slimmed Fig. 1: (a) concise 4-stage pipeline without prose bloat or Sec. 4 numbers; (b) 3-layer 2TBN."""
    setup_style()
    plt.rcParams["figure.constrained_layout.use"] = False
    fig, (ax_l, ax_r) = plt.subplots(
        1, 2, figsize=(DOUBLE_COL_IN * 1.15, 3.65),
        gridspec_kw={"width_ratios": [0.95, 1.15], "wspace": 0.05},
    )
    fig.subplots_adjust(left=0.015, right=0.985, top=0.90, bottom=0.03)

    # --- Panel (a): Slimmed 4-Stage Pipeline ---
    ax_l.set_xlim(0, 10)
    ax_l.set_ylim(0, 10)
    ax_l.axis("off")
    ax_l.set_title("(a) Four-Stage Modeling & Inference Pipeline", fontsize=8.6, fontweight="bold", pad=6, color="#162731")

    stages = [
        (
            7.75, "#EBF6F5", "#0E7C7B",
            "Stage 1: Subsystem-Bounded Grouped PCA (Sec. 3.1)",
            r"$\mathbf{x}_g(t) \;\rightarrow\;$ intra-group PCA & sign alignment $\;\rightarrow\; \mathbf{Z}_g(t)$",
        ),
        (
            5.25, "#EEF3F8", "#3B6998",
            "Stage 2: 1D-GMM Virtual Evidence (Sec. 3.2)",
            r"$Z_{g,i}(t) \;\rightarrow\;$ prior-stripped Gaussian likelihoods $\;\rightarrow\; \boldsymbol{\lambda}_{g,i}(t)$"
            + "\n" + r"(missing telemetry $\rightarrow$ uniform $[1/3,\, 1/3,\, 1/3]^\top$)",
        ),
        (
            2.75, "#F5F1FA", "#6F5AA8",
            "Stage 3: Compact Three-Layer 2TBN & EM (Sec. 3.3)",
            r"$\mathbf{Z}^{(d)}(t) \rightarrow \mathbf{A}(t) \rightarrow C(t)$ + Markov arcs; Dirichlet-smoothed EM",
        ),
        (
            0.25, "#FDF4EE", "#B8643B",
            "Stage 4: Online Filtering & Fault Localization (Sec. 3.4)",
            r"Forward filtering: $P(\mathbf{A}(t) \mid \mathbf{E}(0:t)) \;\rightarrow\; F(t),\, R$"
            + "\n" + r"Trough diagnosis: $P(Z_{g,i}^{(d)}(t^*) = S_2 \mid \mathbf{E}(0:t^*),\, C(t^*) = S_2)$",
        ),
    ]
    box_h = 1.85
    for idx, (y0, fc, ec, title, body) in enumerate(stages):
        ax_l.add_patch(FancyBboxPatch(
            (0.25, y0), 9.50, box_h,
            boxstyle="round,pad=0.05,rounding_size=0.22",
            facecolor=fc, edgecolor=ec, linewidth=1.15, zorder=2,
        ))
        ax_l.text(0.55, y0 + box_h - 0.42, title, ha="left", va="center",
                  fontsize=7.6, fontweight="bold", color=ec, zorder=3)
        ax_l.text(0.55, y0 + 0.62, body, ha="left", va="center",
                  fontsize=6.9, color="#1F2D36", linespacing=1.42, zorder=3)
        if idx < len(stages) - 1:
            next_top = stages[idx + 1][0] + box_h
            ax_l.add_patch(FancyArrowPatch(
                (5.0, y0 - 0.06), (5.0, next_top + 0.06),
                arrowstyle="-|>,head_length=4.5,head_width=2.6",
                color="#334155", linewidth=1.2, zorder=4,
            ))

    # --- Panel (b): Compact Three-Layer 2TBN ---
    ax_r.set_xlim(0, 12.4)
    ax_r.set_ylim(0, 10)
    ax_r.axis("off")
    ax_r.set_title("(b) Compact Three-Layer Two-Time-Slice Bayesian Network (2TBN)", fontsize=8.6, fontweight="bold", pad=6, color="#162731")

    # Slice containers
    for sx, label in ((0.25, r"Time Slice $t - 1$"), (6.55, r"Time Slice $t$")):
        ax_r.add_patch(FancyBboxPatch(
            (sx, 1.55), 5.60, 8.10,
            boxstyle="round,pad=0.05,rounding_size=0.25",
            facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=0.95, linestyle="--", zorder=1,
        ))
        ax_r.text(sx + 2.80, 9.30, label, ha="center", va="center",
                  fontsize=7.6, fontweight="bold", color="#334155", zorder=2)

    def draw_node(cx, cy, w, h, text, fc, ec, ls="-", lw=1.05, fs=6.7, tc="#162731"):
        ax_r.add_patch(FancyBboxPatch(
            (cx - w / 2, cy - h / 2), w, h,
            boxstyle="round,pad=0.03,rounding_size=0.16",
            facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=3,
        ))
        ax_r.text(cx, cy, text, ha="center", va="center",
                  fontsize=fs, fontweight="semibold", color=tc, linespacing=1.18, zorder=4)

    def arrow(p1, p2, color="#1E293B", ls="-", lw=0.95, rad=0.0):
        ax_r.add_patch(FancyArrowPatch(
            p1, p2,
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=4.0,head_width=2.2",
            color=color, linestyle=ls, linewidth=lw, zorder=5,
        ))

    slice_offsets = [0.25, 6.55]
    t_labels = [r"t-1", r"t"]
    z_specs = [
        (1.05, "Comm PC1", "#DDF3F1", "#0E7C7B"),
        (2.80, "Comp PC1", "#E2ECF5", "#3B6998"),
        (4.55, "Energy PC1", "#FBE9DD", "#B8643B"),
    ]
    a_specs = [
        (1.05, "Info Dist."),
        (2.80, "Awareness"),
        (4.55, "Planning"),
    ]
    y_lam, y_z, y_a, y_c = 2.20, 3.85, 6.10, 8.20

    for off, tl in zip(slice_offsets, t_labels):
        # Capability node
        draw_node(off + 2.80, y_c, 2.05, 0.72, rf"$C({tl})$", "#F8DCCB", "#B8643B", fs=7.3)
        # Activity nodes
        for i, (dx, aname) in enumerate(a_specs, 1):
            draw_node(off + dx, y_a, 1.55, 0.88, rf"$A_{i}({tl})$" + "\n" + aname, "#E8E2F4", "#6F5AA8", fs=6.4)
            arrow((off + dx, y_a + 0.46), (off + 2.80 + (i - 2) * 0.35, y_c - 0.38))
        # Latent subsystem nodes + virtual evidence
        for i, (dx, zname, fc, ec) in enumerate(z_specs, 1):
            draw_node(off + dx, y_z, 1.55, 0.88, rf"$Z_{{{i},1}}({tl})$" + "\n" + zname, fc, ec, fs=6.3)
            draw_node(off + dx, y_lam, 1.45, 0.56, rf"$\boldsymbol{{\lambda}}_{i}({tl})$", "#FFFFFF", ec, ls=":", lw=1.0, fs=6.7, tc=ec)
            arrow((off + dx, y_lam + 0.30), (off + dx, y_z - 0.46), color=ec, ls="--", lw=1.0)
        # Intra-slice Z -> A arcs: Comm->A1,A3; Comp->A2,A3; Energy->A2
        arrow((off + 1.05, y_z + 0.46), (off + 1.05, y_a - 0.46))
        arrow((off + 1.25, y_z + 0.46), (off + 4.35, y_a - 0.46))
        arrow((off + 2.80, y_z + 0.46), (off + 2.80, y_a - 0.46))
        arrow((off + 3.00, y_z + 0.46), (off + 4.48, y_a - 0.46))
        arrow((off + 4.55, y_z + 0.46), (off + 2.98, y_a - 0.46))

    # Inter-slice Markov arcs (routed cleanly above/below node boxes)
    arrow((0.25 + 3.85, y_c), (6.55 + 1.75, y_c), color="#B8643B", ls="--", lw=1.05)
    for dx, dy_off, rad in ((1.05, 0.42, -0.16), (2.80, 0.42, -0.12), (4.55, -0.42, 0.12)):
        arrow((0.25 + dx + 0.35, y_a + dy_off),
              (6.55 + dx - 0.35, y_a + dy_off),
              color="#6F5AA8", ls="--", lw=0.90, rad=rad)
    for (dx, _, _, ec), dy_off, rad in zip(z_specs, (0.42, 0.42, -0.42), (-0.16, -0.12, 0.12)):
        arrow((0.25 + dx + 0.35, y_z + dy_off),
              (6.55 + dx - 0.35, y_z + dy_off),
              color=ec, ls="--", lw=0.90, rad=rad)

    # Clean arc-only legend box (no premature Sec. 4 numbers)
    ax_r.add_patch(FancyBboxPatch(
        (0.25, 0.25), 11.90, 0.92,
        boxstyle="round,pad=0.04,rounding_size=0.18",
        facecolor="#F1F5F9", edgecolor="#CBD5E1", linewidth=0.85, zorder=2,
    ))
    leg_y = 0.71
    ax_r.plot([0.55, 1.35], [leg_y, leg_y], color="#1E293B", lw=1.15, zorder=3)
    ax_r.text(1.50, leg_y, "Intra-slice causal arc", va="center", ha="left", fontsize=6.9, color="#1E293B", zorder=3)
    ax_r.plot([4.35, 5.15], [leg_y, leg_y], color="#0E7C7B", lw=1.15, ls="--", zorder=3)
    ax_r.text(5.30, leg_y, "Inter-slice Markov arc", va="center", ha="left", fontsize=6.9, color="#1E293B", zorder=3)
    ax_r.plot([8.20, 9.00], [leg_y, leg_y], color="#6F5AA8", lw=1.15, ls=":", zorder=3)
    ax_r.text(9.15, leg_y, "Virtual-evidence input", va="center", ha="left", fontsize=6.9, color="#1E293B", zorder=3)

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
