"""Render the audited four-arm discovery curves."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/surrogate_round7_20261024"
curve = pd.read_csv(OUT / "development_discovery_curve.csv")
colors = {"A_random": "#888888", "B_xgb_dynamic": "#1b6d95",
          "C_xgb_static": "#d48431", "D_rf_dynamic": "#34834a"}
labels = {"A_random": "Random", "B_xgb_dynamic": "XGB dynamic",
          "C_xgb_static": "XGB static", "D_rf_dynamic": "RF dynamic"}
fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.7), constrained_layout=True)
for arm in labels:
    part = curve[curve.arm == arm].sort_values("batch")
    n = part.batch.to_numpy() * 20
    axes[0].plot(n, part.mean_discovery_regret, "o-", color=colors[arm],
                 linewidth=1.8, markersize=4, label=labels[arm])
    axes[1].plot(n, part.mean_pool_top10_recall, "o-", color=colors[arm],
                 linewidth=1.8, markersize=4, label=labels[arm])
axes[0].set(ylabel="Discovery regret (lower is better)", xlabel="New queries", xticks=[20, 40, 60, 80, 100])
axes[1].set(ylabel="P0 top-10% recall", xlabel="New queries", xticks=[20, 40, 60, 80, 100])
for ax in axes:
    ax.grid(alpha=.25, linewidth=.6)
    ax.spines[["top", "right"]].set_visible(False)
axes[1].legend(frameon=False, fontsize=8, loc="best")
fig.savefig(OUT / "development_discovery_curve.png", dpi=180)
plt.close(fig)
