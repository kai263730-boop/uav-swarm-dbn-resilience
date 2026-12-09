import numpy as np
from src.visualization.plot_style import apply_style, save_figure

import seaborn as sns
from matplotlib import pyplot as plt
from scipy.stats import norm

from src.simulator.uav_swarm_env import FEATURES, FEATURES_ZH


MODELS = ("raw_full", "raw_noisymax", "pca_hard", "pca_gmm", "lstm")
MODEL_LABELS = {
    "en": ("Raw DBN", "Raw Noisy-MAX", "Hard PCA-DBN", "GMM PCA-DBN", "Direct LSTM"),
    "zh": ("原始全节点 DBN", "原始 Noisy-MAX DBN", "硬离散 PCA-DBN", "纯似然 PCA-DBN", "直接回归 LSTM"),
}
COLORS = ("#547080", "#BC7047", "#8275A8", "#117F78", "#D49A2A")
STATE_COLORS = ("#167769", "#D19442", "#A94450")
GROUP_LABELS = {"communication": "通信", "computing": "计算与传感", "energy": "能源与平台"}


class Figures:
    def __init__(self, directory, language, dpi):
        self.path, self.language, self.dpi = directory, language, dpi
        apply_style(language)

    def text(self, chinese, english):
        return chinese if self.language == "zh" else english

    def labels(self, ids):
        vocabulary = FEATURES_ZH if self.language == "zh" else FEATURES
        return [vocabulary[index] for index in ids]

    def component_label(self, value):
        group, number = value.rsplit("_PC", 1)
        label = self.text(GROUP_LABELS.get(group, group), group.replace("_", " ").title())
        return f"{label} PC{number}"

    def save(self, figure, name):
        save_figure(figure, self.path / name, self.dpi)

    def correlation(self, raw, pipeline):
        fig, ax = plt.subplots(figsize=(10, 8))
        names = self.labels(pipeline.pca.indices)
        sns.heatmap(np.corrcoef(raw, rowvar=False), vmin=-1, vmax=1, center=0, cmap="vlag",
                    xticklabels=names, yticklabels=names, square=True, ax=ax)
        ax.collections[0].colorbar.solids.set_rasterized(False)
        ax.tick_params(axis="x", labelrotation=55)
        ax.tick_params(axis="y", labelrotation=0)
        ax.set_title(self.text("原始监测指标 Pearson 相关系数", "Pearson correlations of raw indicators"))
        self.save(fig, "fig01_correlation")

    def pca(self, pipeline):
        groups = pipeline.pca.diagnostics_
        fig, axes = plt.subplots(2, len(groups), figsize=(max(10, len(groups) * 4), 7), squeeze=False)
        for col, (name, detail) in enumerate(groups.items()):
            ax = axes[0, col]
            eig = detail["eigenvalues"]
            ax.plot(np.arange(len(eig)) + 1, eig, marker="o", color=COLORS[3])
            ax.axhline(1, color="#778288", ls="--", lw=1)
            ax.set(xlabel=self.text("主成分", "Principal component"), ylabel=self.text("特征值", "Eigenvalue"),
                   title=self.text(GROUP_LABELS.get(name, name), name.replace("_", " ").title()))
            loadings = pipeline.pca.components_[name] * np.sqrt(eig[:detail["components"]])[:, None]
            sns.heatmap(loadings, vmin=-1, vmax=1, center=0, cmap="vlag", annot=True, fmt=".2f",
                        xticklabels=self.labels(detail["indices"]), yticklabels=[f"PC{i+1}" for i in range(len(loadings))],
                        ax=axes[1, col], cbar=col == len(groups) - 1)
            if col == len(groups) - 1:
                axes[1, col].collections[0].colorbar.solids.set_rasterized(False)
            axes[1, col].tick_params(axis="x", labelrotation=48)
        self.save(fig, "fig02_pca")

    def gmm(self, pcs, pipeline):
        gmm, z = pipeline.gmms_[0], pcs[:, 0]
        grid = np.linspace(z.min() - .35, z.max() + .35, 500)
        fig, ax = plt.subplots(figsize=(8, 4.4))
        ax.hist(z, bins=42, density=True, color="#D3DBE0", label=self.text("训练集经验密度", "Training histogram"))
        mix = np.zeros_like(grid)
        for state, color in enumerate(STATE_COLORS):
            y = gmm.weights_[state] * norm.pdf(grid, gmm.means_[state], np.sqrt(gmm.variances_[state]))
            ax.plot(grid, y, color=color, label=f"$S_{state}$")
            mix += y
        ax.plot(grid, mix, color="#34434A", lw=1.0, label=self.text("混合密度", "Mixture density"))
        for i, threshold in enumerate(pipeline.pc_thresholds_[0]):
            ax.axvline(threshold, ls="--", color="#59636A", lw=1,
                       label=self.text("硬离散边界", "Hard threshold") if i == 0 else None)
        ax.set(xlabel=self.component_label(pipeline.pc_names_[0]), ylabel=self.text("概率密度", "Probability density"))
        ax.legend(frameon=False, ncol=3)
        self.save(fig, "fig03_gmm")

    def comparison(self, trajectory, curves):
        fig, (ax, zoom) = plt.subplots(
            1, 2, figsize=(11, 4.7), sharey=True, gridspec_kw={"width_ratios": [2.45, 1]}
        )
        start, end = int(trajectory["t_d"]), int(trajectory["t_r"])
        for panel in (ax, zoom):
            panel.plot(trajectory["F_true"], color="#162731", lw=2, label=self.text("覆盖回传真值", "Observed coverage and delivery"))
            for model, color, label in zip(MODELS, COLORS, MODEL_LABELS[self.language]):
                panel.plot(curves[model], color=color, lw=1.35, label=label)
        zoom.set_xlim(max(0, start - 1), min(len(trajectory["F_true"]) - 1, start + 10))
        zoom.set_title(self.text("扰动初期", "Disturbance onset"))
        zoom.set_xlabel(self.text("时间步", "Time step"))
        for panel in (ax, zoom):
            panel.axvspan(start, end, color="#AAB6BC", alpha=.15, zorder=-2)
        ax.set(xlabel=self.text("时间步", "Time step"), ylabel=self.text("体系性能", "System performance"), ylim=(0, 1.03))
        lines, labels = ax.get_legend_handles_labels()
        fig.legend(lines, labels, loc="outside upper center", ncol=3, frameon=False)
        self.save(fig, "fig04_comparison")

    def sensitivity(self, summary):
        fig, ax = plt.subplots(figsize=(8, 4.6))
        for model, color, label in zip(MODELS, COLORS, MODEL_LABELS[self.language]):
            data = summary.loc[summary["model"] == model].sort_values("k")
            x, y, sd = (data[column].to_numpy() for column in ("k", "mean_rmse", "std_rmse"))
            ax.plot(x, y, color=color, label=label, marker="o")
            ax.fill_between(x, np.maximum(0, y - sd), y + sd, color=color, alpha=.15)
        ax.set(xticks=sorted(summary["k"].unique()), xlabel=self.text("训练轨迹数 K", "Training trajectories K"),
               ylabel=self.text("测试 RMSE（均值 ± 标准差）", "Test RMSE (mean ± SD)"))
        ax.legend(frameon=False)
        self.save(fig, "fig05_sensitivity")

    def diagnosis(self, time, pcs, sensors):
        fig, (top, bottom) = plt.subplots(1, 2, figsize=(11, 6), gridspec_kw={"width_ratios": [1, 1.55]})
        top.barh(pcs["component"].map(self.component_label), pcs["failure_probability"], color=COLORS[3])
        top.invert_yaxis()
        top.set(xlim=(0, 1), xlabel=self.text("后验失效概率", "Posterior failure probability"))
        top.set_title(self.text(f"谷底时刻 t = {time}", f"Trough at t = {time}"))
        bottom.barh(sensors["indicator_zh" if self.language == "zh" else "indicator"], sensors["contribution"], color=COLORS[0])
        bottom.invert_yaxis()
        bottom.set_xlabel(self.text("绝对载荷加权贡献度", "Absolute-loading weighted contribution"))
        self.save(fig, "fig06_diagnosis")
