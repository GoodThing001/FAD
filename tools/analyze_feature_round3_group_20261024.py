"""Paired group-selection effects, stability, distance and cost."""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "evidence/feature_round3_20261024/runs"
OUT = ROOT / "reports/feature_round3_20261024"
PLAN = ROOT / "configs/experiments/feature_round3_20261024/frozen_plan.json"
RUNS = {"random": "feature_round3_group_development_random_20261024",
        "motif": "feature_round3_group_development_motif_20261024"}
METRICS = ("spearman", "top10_recall", "best10_regret")


def interval(values: np.ndarray) -> list[float]:
    rng = np.random.default_rng(41024)
    means = rng.choice(values, size=(10000, len(values)), replace=True).mean(axis=1)
    return [float(v) for v in np.quantile(means, [.025, .975])]


def paired(metrics: pd.DataFrame, candidate: str, baseline: str) -> dict:
    a = metrics.loc[metrics.recipe_id.eq(candidate)].set_index("seed").sort_index()
    b = metrics.loc[metrics.recipe_id.eq(baseline)].set_index("seed").sort_index()
    assert len(a) == len(b) == 30 and a.index.equals(b.index)
    record = {"candidate": candidate, "baseline": baseline}
    for name in METRICS:
        delta = (b[name].to_numpy() - a[name].to_numpy() if name == "best10_regret"
                 else a[name].to_numpy() - b[name].to_numpy())
        record[name] = {"mean_benefit": float(delta.mean()), "ci95": interval(delta),
                        "wins": int(np.sum(delta > 1e-12)),
                        "ties": int(np.sum(np.abs(delta) <= 1e-12)),
                        "losses": int(np.sum(delta < -1e-12))}
    return record


def score(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    n = max(1, int(np.ceil(len(y) * .1)))
    return {"spearman": float(np.corrcoef(rankdata(y), rankdata(pred))[0, 1]),
            "top10_recall": len(set(np.argsort(y)[:n]) & set(np.argsort(pred)[:n])) / n,
            "best10_regret": float(np.min(y[np.argsort(pred)[:10]]) - np.min(y))}


def phase(name: str) -> tuple[pd.DataFrame, dict, list[dict], list[dict]]:
    run_id = RUNS[name]
    audit = json.loads((OUT / f"{run_id}_audit.json").read_text(encoding="utf-8"))
    assert audit["status"] == "PASS" and audit["prediction_files"] == 210
    run = EVIDENCE / run_id
    metrics = pd.read_csv(run / "metrics.csv")
    comparisons = {}
    for candidate, baseline in (("S01", "B02"), ("S02", "B02"),
                                ("S01", "S00"), ("S02", "S00")):
        comparisons[f"{candidate}:{baseline}"] = paired(metrics, candidate, baseline)
    chosen = []
    strata = []
    for seed in sorted(metrics.seed.unique()):
        selection = json.loads((run / "checkpoints" / f"selection_{seed}.json").read_text(encoding="utf-8"))
        one = set(selection["selected_one"])
        two = set(selection["selected_two"])
        chosen += [{"phase": name, "seed": seed, "strategy": "S01", "group": group}
                   for group in one]
        chosen += [{"phase": name, "seed": seed, "strategy": "S02", "group": group}
                   for group in two]
        for row in metrics.loc[metrics.seed.eq(seed)].itertuples(index=False):
            pred = pd.read_csv(run / "checkpoints/cells" / row.prediction_file)
            for band, mask in (("1", pred.min_train_hamming.eq(1)),
                               ("2", pred.min_train_hamming.eq(2)),
                               ("3plus", pred.min_train_hamming.ge(3))):
                subset = pred.loc[mask]
                result = {"phase": name, "seed": seed, "recipe_id": row.recipe_id,
                          "distance_band": band, "n_test": len(subset)}
                if len(subset) >= 20 and subset.truth.nunique() > 2 and subset.prediction.nunique() > 1:
                    result.update(score(subset.truth.to_numpy(), subset.prediction.to_numpy()))
                else:
                    result.update({key: np.nan for key in METRICS})
                strata.append(result)
    stability = []
    for strategy in ("S01", "S02"):
        selections = []
        for seed in sorted(metrics.seed.unique()):
            record = json.loads((run / "checkpoints" / f"selection_{seed}.json").read_text(encoding="utf-8"))
            selections.append(set(record["selected_one" if strategy == "S01" else "selected_two"]))
        jaccard = [len(a & b) / len(a | b) for a, b in itertools.combinations(selections, 2)]
        stability.append({"phase": name, "strategy": strategy,
                          "mean_pairwise_jaccard": float(np.mean(jaccard)),
                          "median_pairwise_jaccard": float(np.median(jaccard)),
                          "outer_seeds": len(selections)})
    means = {recipe: {key: float(group[key].mean()) for key in METRICS}
             for recipe, group in metrics.groupby("recipe_id")}
    costs = {recipe: {"median_fit_seconds": float(group.fit_seconds.median()),
                      "median_preprocess_seconds": float(group.preprocess_seconds.median()),
                      "median_assembly_predict_seconds": float((group.feature_assembly_seconds +
                                                                  group.predict_seconds).median()),
                      "median_group_selection_seconds": float(group.group_selection_seconds.median()),
                      "median_total_seconds": float(group.total_seconds.median()),
                      "raw_feature_columns_median": float(group.raw_feature_columns.median())}
             for recipe, group in metrics.groupby("recipe_id")}
    return metrics, {"means": means, "comparisons": comparisons,
                     "costs": costs, "stability": stability}, chosen, strata


def main() -> None:
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    OUT.mkdir(parents=True, exist_ok=True)
    random, random_summary, random_chosen, random_strata = phase("random")
    motif, motif_summary, motif_chosen, motif_strata = phase("motif")
    chosen = pd.DataFrame(random_chosen + motif_chosen)
    chosen.to_csv(OUT / "group_selection_per_seed.csv", index=False)
    frequency = chosen.groupby(["phase", "strategy", "group"]).size().reset_index(name="seeds_selected")
    frequency.to_csv(OUT / "group_selection_frequency.csv", index=False)
    strata = pd.DataFrame(random_strata + motif_strata)
    strata.to_csv(OUT / "group_distance_per_seed.csv", index=False)
    strata_summary = strata.groupby(["phase", "recipe_id", "distance_band"]).agg(
        mean_n_test=("n_test", "mean"), evaluable_seeds=("spearman", "count"),
        mean_spearman=("spearman", "mean"), mean_top10_recall=("top10_recall", "mean"),
        mean_best10_regret=("best10_regret", "mean")).reset_index()
    strata_summary.to_csv(OUT / "group_distance_summary.csv", index=False)
    gate = plan["ranking_gate"]
    promotion = []
    for candidate in ("S01", "S02"):
        r = random_summary["comparisons"][f"{candidate}:B02"]
        m = motif_summary["comparisons"][f"{candidate}:B02"]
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
    selected = max(eligible, key=lambda item: (item["random"]["spearman"]["mean_benefit"],
                                               -int(item["candidate"][-1]))) if eligible else None
    result = {"runs": RUNS, "random": random_summary, "motif": motif_summary,
              "group_gate": gate, "promotion": promotion,
              "selected_group_recipe": selected["candidate"] if selected else None}
    (OUT / "group_development_summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"selected_group_recipe": result["selected_group_recipe"],
                      "primary_random_deltas": {item["candidate"]: item["random"]["spearman"]
                                                for item in promotion}}, ensure_ascii=False))


if __name__ == "__main__":
    main()
