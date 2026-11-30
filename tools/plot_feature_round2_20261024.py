"""Draw the frozen second-round comparisons from audited development outputs."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/feature_round2_20261024"


def main() -> None:
    result = json.loads((OUT / "development_paired_and_promotion.json").read_text(encoding="utf-8"))
    contrasts = [item for item in result["contrasts"]
                 if item["route"] in ("primary_ranking_contrasts", "cost_route_contrasts")]
    means = pd.read_csv(OUT / "development_metric_means.csv")
    costs = pd.read_csv(OUT / "development_cost.csv")
    strata = pd.read_csv(OUT / "distance_strata_summary.csv")
    plt.rcParams.update({"font.size": 10, "figure.dpi": 140, "savefig.dpi": 180})

    fig, ax = plt.subplots(figsize=(8.2, 4.8), layout="constrained")
    y = np.arange(len(contrasts))
    for offset, phase, color in ((-.16, "random", "#2465a5"), (.16, "motif", "#c76d27")):
        values = [row[phase]["spearman"] for row in contrasts]
        centers = np.array([value["mean"] for value in values])
        bounds = np.array([value["ci95"] for value in values])
        ax.errorbar(centers, y + offset,
                    xerr=np.vstack([centers - bounds[:, 0], bounds[:, 1] - centers]),
                    fmt="o", markersize=4.5, capsize=2, color=color, label=phase)
    ax.axvline(0, linewidth=.8, color="#555555")
    ax.set_yticks(y, [row["pair"].replace(":", " vs ") for row in contrasts])
    ax.invert_yaxis()
    ax.set_xlabel("Paired Spearman difference (95% seed-bootstrap CI)")
    ax.set_title("Frozen feature contrasts")
    ax.legend(frameon=False)
    ax.grid(axis="x", alpha=.2)
    fig.savefig(OUT / "figure_1_frozen_paired_spearman.png")
    plt.close(fig)

    frame = means.loc[means.phase.eq("random")].merge(costs, on="recipe_id", validate="one_to_one")
    fig, ax = plt.subplots(figsize=(8.2, 5.2), layout="constrained")
    baseline = frame.recipe_id.str.startswith("B")
    ax.scatter(frame.loc[baseline, "median_assembly_plus_predict_seconds"],
               frame.loc[baseline, "mean_spearman"], color="#333333", s=42, label="fixed controls")
    ax.scatter(frame.loc[~baseline & ~frame.recipe_id.eq("FUSION"), "median_assembly_plus_predict_seconds"],
               frame.loc[~baseline & ~frame.recipe_id.eq("FUSION"), "mean_spearman"],
               color="#2465a5", s=42, label="round-two recipes")
    offsets = {"B01": (-8, 9), "F02": (3, -13), "B02": (10, -9), "F01": (-9, -15),
               "B03": (4, 6), "B04": (4, 4), "F03": (4, -9), "F04": (4, 6),
               "F08": (4, 4), "F09": (4, 4)}
    for row in frame.itertuples(index=False):
        if row.recipe_id in offsets:
            ax.annotate(row.recipe_id, (row.median_assembly_plus_predict_seconds, row.mean_spearman),
                        xytext=offsets[row.recipe_id], textcoords="offset points", fontsize=8)
    ax.set_xlabel("Median feature assembly + batch prediction (s)")
    ax.set_ylabel("Mean Spearman, 30 random splits")
    ax.set_title("Ranking quality and measured batch cost")
    ax.legend(frameon=False)
    ax.grid(alpha=.2)
    fig.savefig(OUT / "figure_2_quality_cost.png")
    plt.close(fig)

    ids = ["B02", "B03", "F08", "F09", "FUSION"]
    panel = strata.loc[strata.phase.eq("motif") & strata.recipe_id.isin(ids)]
    bands = ["2", "3plus"]
    fig, ax = plt.subplots(figsize=(8.2, 4.8), layout="constrained")
    for recipe_id, group in panel.groupby("recipe_id", sort=False):
        group = group.set_index("distance_band").reindex(bands)
        ax.plot(range(2), group.mean_spearman, marker="o", label=recipe_id)
    ax.set_xticks(range(2), ["2", "3+"])
    ax.set_xlabel("Nearest training sequence: Hamming distance at 12 design sites")
    ax.set_ylabel("Mean Spearman on evaluable motif-group splits")
    ax.set_title("Fragment extrapolation by sequence distance (distance 1: too few per split)")
    ax.legend(frameon=False, ncol=2)
    ax.grid(alpha=.2)
    fig.savefig(OUT / "figure_3_motif_distance.png")
    plt.close(fig)

    confirmation_path = OUT / "confirmation_summary.json"
    if confirmation_path.is_file():
        confirmation = json.loads(confirmation_path.read_text(encoding="utf-8"))
        chosen = [row for row in confirmation["paired"]
                  if row["candidate"] != "FUSION" or row["baseline"] in ("B01", "B02")]
        fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.2), layout="constrained")
        labels = [f"{row['candidate']} vs {row['baseline']}" for row in chosen]
        for ax, metric, title in zip(axes,
                                     ("spearman", "top10_recall", "best10_regret"),
                                     ("Spearman", "Top-10% recall", "Best-10 regret benefit")):
            centers = np.array([row[metric]["mean_benefit"] for row in chosen])
            bounds = np.array([row[metric]["ci95"] for row in chosen])
            ax.errorbar(centers, np.arange(len(chosen)),
                        xerr=np.vstack([centers - bounds[:, 0], bounds[:, 1] - centers]),
                        fmt="o", capsize=2, color="#2465a5")
            ax.axvline(0, linewidth=.8, color="#555555")
            ax.set_yticks(np.arange(len(chosen)), labels if ax is axes[0] else [])
            ax.invert_yaxis()
            ax.set_title(title)
            ax.grid(axis="x", alpha=.2)
        fig.suptitle("100-seed confirmation: paired benefit (positive favors candidate)")
        fig.savefig(OUT / "figure_4_confirmation_paired.png")
        plt.close(fig)
    print("PASS: figures")


if __name__ == "__main__":
    main()
