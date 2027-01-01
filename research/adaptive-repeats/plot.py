"""Draws results/loss.png from results/results.json: python research/adaptive-repeats/plot.py (needs matplotlib)."""
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
ARMS = {"even": ("Even passes", "#257de0"), "loss": ("Highest loss", "#f47230"), "detail": ("Loss for its detail", "#00b894")}
INK, SOFT = "#191919", "#666666"

data = json.loads((HERE / "results/results.json").read_text())
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": SOFT,
                     "xtick.color": SOFT, "ytick.color": SOFT})
fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), dpi=140)
for ax, key, title in zip(axes, ("weak", "rest"), ("Back-facing portraits (the weak group)", "All other held-out sprites")):
    for arm, (label, colour) in ARMS.items():
        runs = np.array([list(data[arm][s][key].values()) for s in "01"])
        steps = [int(s) for s in data[arm]["0"][key]]
        ax.fill_between(steps, runs.min(0), runs.max(0), color=colour, alpha=0.15, lw=0)
        ax.plot(steps, runs.mean(0), color=colour, lw=2, label=label)
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.set_xlabel("Training step")
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(length=0)
axes[0].set_ylabel("Held-out loss (lower is better)")
fig.legend(*axes[0].get_legend_handles_labels(), loc="upper left", ncol=3, frameon=False, bbox_to_anchor=(0.05, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.93))
fig.savefig(HERE / "results/loss.png", facecolor="white")
