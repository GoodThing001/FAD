"""Paired development and promotion of the predeclared rank-fusion schemes."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "evidence/feature_round3_20261024/runs"
OUT = ROOT / "reports/feature_round3_20261024"
PLAN = ROOT / "configs/experiments/feature_round3_20261024/frozen_plan.json"
RUNS = {"random": "feature_round3_fusion_development_random_20261024",
        "motif": "feature_round3_fusion_development_motif_20261024"}
METRICS = ("spearman", "top10_recall", "best10_regret")


def interval(values: np.ndarray) -> list[float]:
    rng = np.random.default_rng(41024)
    means = rng.choice(values, size=(10000, len(values)), replace=True).mean(axis=1)
    return [float(v) for v in np.quantile(means, [.025, .975])]


def compare(frame: pd.DataFrame, candidate: str, baseline: str) -> dict:
    a = frame.loc[frame.recipe_id.eq(candidate)].set_index("seed").sort_index()
    b = frame.loc[frame.recipe_id.eq(baseline)].set_index("seed").sort_index()
    assert len(a) == len(b) == 30 and a.index.equals(b.index)
    out = {"candidate": candidate, "baseline": baseline}
    for key in METRICS:
        diff = (b[key].to_numpy() - a[key].to_numpy() if key == "best10_regret"
                else a[key].to_numpy() - b[key].to_numpy())
        out[key] = {"mean_benefit": float(np.mean(diff)), "ci95": interval(diff),
                    "wins": int(np.sum(diff > 1e-12)),
                    "ties": int(np.sum(np.abs(diff) <= 1e-12)),
                    "losses": int(np.sum(diff < -1e-12))}
    return out


def score(y: np.ndarray, pred: np.ndarray, canonical_index: np.ndarray) -> dict:
    top = max(1, int(np.ceil(len(y) * .1)))
    order = np.lexsort((canonical_index, np.round(pred, 12)))
    return {"spearman": float(np.corrcoef(rankdata(y), rankdata(pred))[0, 1]),
            "top10_recall": len(set(np.argsort(y)[:top]) & set(order[:top])) / top,
            "best10_regret": float(np.min(y[order[:10]]) - np.min(y))}


def phase(phase_name: str) -> tuple[pd.DataFrame, dict, list[dict]]:
    run_id = RUNS[phase_name]
    audit = json.loads((OUT / f"{run_id}_audit.json").read_text(encoding="utf-8"))
    assert audit["status"] == "PASS"
    run = EVIDENCE / run_id
    frame = pd.read_csv(OUT / audit["canonical_metrics_file"])
    candidates = [recipe for recipe in frame.recipe_id.unique() if recipe != "F_EQ"]
    assert len(frame) == 30 * (len(candidates) + 1)
    comparisons = {candidate: compare(frame, candidate, "F_EQ") for candidate in candidates}
    weights = []
    strata = []
    for seed in sorted(frame.seed.unique()):
        record = json.loads((run / "checkpoints" / f"weights_{seed}.json").read_text(encoding="utf-8"))
        weights.append({"phase": phase_name, "seed": seed,
                        "weight_index": record["chosen_weight_index"],
                        "weights": "+".join(f"{w:.3f}" for w in record["chosen_weights"]),
                        "inner_mean_spearman": record["candidate_mean_spearman"][
                            record["chosen_weight_index"]]})
        for row in frame.loc[frame.seed.eq(seed)].itertuples(index=False):
            prediction = pd.read_csv(run / "checkpoints/cells" / row.prediction_file)
            for band, mask in (("1", prediction.min_train_hamming.eq(1)),
                               ("2", prediction.min_train_hamming.eq(2)),
                               ("3plus", prediction.min_train_hamming.ge(3))):
                subset = prediction.loc[mask]
                item = {"phase": phase_name, "seed": seed,
                        "recipe_id": row.recipe_id, "distance_band": band,
                        "n_test": len(subset)}
                if len(subset) >= 20 and subset.truth.nunique() > 2 and subset.prediction.nunique() > 1:
                    item.update(score(subset.truth.to_numpy(), subset.prediction.to_numpy(),
                                      subset.canonical_index.to_numpy()))
                else:
                    item.update({key: np.nan for key in METRICS})
                strata.append(item)
    means = {recipe: {key: float(group[key].mean()) for key in METRICS}
             for recipe, group in frame.groupby("recipe_id")}
    costs = {recipe: {"median_member_fit_seconds": float(group.member_fit_seconds.median()),
                      "median_member_assembly_predict_seconds": float(
                          group.member_assembly_predict_seconds.median()),
                      "median_group_selection_seconds": float(group.group_selection_seconds.median()),
                      "median_weight_selection_seconds": float(group.weight_selection_seconds.median())}
             for recipe, group in frame.groupby("recipe_id")}
    return frame, {"means": means, "comparisons": comparisons, "costs": costs,
                   "weight_choice_frequency": pd.DataFrame(weights).weight_index.value_counts().sort_index().to_dict()}, strata


def main() -> None:
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    random, random_summary, random_strata = phase("random")
    motif, motif_summary, motif_strata = phase("motif")
    strata = pd.DataFrame(random_strata + motif_strata)
    strata.to_csv(OUT / "fusion_distance_per_seed.csv", index=False)
    strata.groupby(["phase", "recipe_id", "distance_band"]).agg(
        mean_n_test=("n_test", "mean"), evaluable_seeds=("spearman", "count"),
        mean_spearman=("spearman", "mean"), mean_top10_recall=("top10_recall", "mean"),
        mean_best10_regret=("best10_regret", "mean")).reset_index().to_csv(
            OUT / "fusion_distance_summary.csv", index=False)
    gate = plan["ranking_gate"]
    promotion = []
    for candidate in random_summary["comparisons"]:
        r = random_summary["comparisons"][candidate]
        m = motif_summary["comparisons"][candidate]
        passed = (r["spearman"]["mean_benefit"] >= gate["mean_paired_spearman_at_least"]
                  and r["spearman"]["ci95"][0] > gate["bootstrap_ci95_lower_above"]
                  and r["spearman"]["wins"] / 30 >= gate["win_fraction_at_least"]
                  and r["top10_recall"]["mean_benefit"] >= gate["random_top10_recall_delta_at_least"]
                  and r["best10_regret"]["mean_benefit"] >= -gate["random_best10_regret_increase_at_most"]
                  and m["spearman"]["mean_benefit"] >= gate["motif_spearman_delta_at_least"]
                  and m["top10_recall"]["mean_benefit"] >= gate["motif_top10_recall_delta_at_least"]
                  and m["best10_regret"]["mean_benefit"] >= -gate["motif_best10_regret_increase_at_most"])
        promotion.append({"candidate": candidate, "passed": bool(passed),
                          "random": r, "motif": m})
    eligible = [item for item in promotion if item["passed"]]
    winner = max(eligible, key=lambda item: (item["random"]["spearman"]["mean_benefit"],
                                             int(item["candidate"] == "F_W3"))) if eligible else None
    result = {"runs": RUNS, "random": random_summary, "motif": motif_summary,
              "promotion": promotion,
              "selected_fusion_recipe": winner["candidate"] if winner else None}
    (OUT / "fusion_development_summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"selected_fusion_recipe": result["selected_fusion_recipe"],
                      "primary_random_deltas": {item["candidate"]: item["random"]["spearman"]
                                                for item in promotion}}, ensure_ascii=False))


if __name__ == "__main__":
    main()
