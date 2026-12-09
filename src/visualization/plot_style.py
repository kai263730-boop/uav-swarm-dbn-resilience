from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager


def apply_style(language):
    if language not in ("zh", "en"):
        raise ValueError("Select zh or en labels")
    available = {font.name for font in font_manager.fontManager.ttflist}
    chinese = ["Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "SimSun", "WenQuanYi Zen Hei"]
    fonts = [family for family in chinese if family in available] if language == "zh" else []
    plt.rcParams.update({
        "font.family": fonts + ["DejaVu Sans"], "axes.unicode_minus": False,
        "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "medium",
        "figure.constrained_layout.use": True, "pdf.fonttype": 42, "font.size": 10,
    })


def save_figure(figure, stem, dpi=300):
    for extension in (".png", ".pdf"):
        figure.savefig(Path(stem).with_suffix(extension), dpi=dpi, facecolor="white")
    plt.close(figure)
