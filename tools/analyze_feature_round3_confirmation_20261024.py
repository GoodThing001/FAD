"""Summarize frozen 100-seed decisions without treating repeats as external samples."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/experiments/feature_round3_20261024"
EVIDENCE = ROOT / "evidence/feature_round3_20261024/runs"
OUT = ROOT / "reports/feature_round3_20261024"
METRICS = ("spearman", "top10_recall", "best10_regret")


def interval(values: np.ndarray) -> list[float]:
    rng = np.random.default_rng(42024)
    means = rng.choice(values, size=(10000, len(values)), replace=True).mean(axis=1)
    return [float(value) for value in np.quantile(means, [.025, .975])]


def compare(frame: pd.DataFrame, candidate: str, baseline: str) -> dict:
    a = frame.loc[frame.recipe_id.eq(candidate)].set_index("seed").sort_index()
    b = frame.loc[frame.recipe_id.eq(baseline)].set_index("seed").sort_index()
    assert len(a) == len(b) == 100 and a.index.equals(b.index)
    out = {"candidate": candidate, "baseline": baseline}
    for metric in METRICS:
        effect = (b[metric].to_numpy() - a[metric].to_numpy() if metric == "best10_regret"
                  else a[metric].to_numpy() - b[metric].to_numpy())
        out[metric] = {"mean_benefit": float(effect.mean()), "ci95": interval(effect),
                       "wins": int(np.sum(effect > 1e-12)),
                       "ties": int(np.sum(np.abs(effect) <= 1e-12)),
                       "losses": int(np.sum(effect < -1e-12))}
    return out


def score(y: np.ndarray, pred: np.ndarray) -> dict:
    top = max(1, int(np.ceil(len(y) * .1)))
    return {"spearman": float(np.corrcoef(rankdata(y), rankdata(pred))[0, 1]),
            "top10_recall": len(set(np.argsort(y)[:top]) & set(np.argsort(pred)[:top])) / top,
            "best10_regret": float(np.min(y[np.argsort(pred)[:10]]) - np.min(y))}


def distance_rows(run: Path, frame: pd.DataFrame, category: str) -> list[dict]:
    rows = []
    for row in frame.itertuples(index=False):
        prediction = pd.read_csv(run / "checkpoints/cells" / row.prediction_file)
        for band, mask in (("1", prediction.min_train_hamming.eq(1)),
                           ("2", prediction.min_train_hamming.eq(2)),
                           ("3plus", prediction.min_train_hamming.ge(3))):
            subset = prediction.loc[mask]
            result = {"category": category, "seed": row.seed,
                      "recipe_id": row.recipe_id, "distance_band": band,
                      "n_test": len(subset)}
            if len(subset) >= 20 and subset.truth.nunique() > 2 and subset.prediction.nunique() > 1:
                result.update(score(subset.truth.to_numpy(), subset.prediction.to_numpy()))
            else:
                result.update({metric: np.nan for metric in METRICS})
            rows.append(result)
    return rows


def main() -> None:
    decision = json.loads((CONFIG / "STAGE3_FROZEN.json").read_text(encoding="utf-8"))
    selected_group = decision["selected_group_recipe"]
    selected_fusion = decision["selected_fusion_recipe"]
    if not selected_group and not selected_fusion:
        result = {"status": "NO_CANDIDATE_PROMOTED", "confirmation_seeds": 0}
        (OUT / "confirmation_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result))
        return
    group_id = "feature_round3_group_confirmation_20261024"
    fusion_id = "feature_round3_fusion_confirmation_20261024"
    for run_id in (group_id, fusion_id):
        audit = json.loads((OUT / f"{run_id}_audit.json").read_text(encoding="utf-8"))
        assert audit["status"] == "PASS" and audit["exact_outer_splits"] == 100
    group_run, fusion_run = EVIDENCE / group_id, EVIDENCE / fusion_id
    group = pd.read_csv(group_run / "metrics.csv")
    fusion = pd.read_csv(fusion_run / "metrics.csv")
    summaries = {}
    for category, frame in (("group", group), ("fusion", fusion)):
        summaries[category] = {
            recipe_id: {name: {"mean": float(values[name].mean()),
                              "ci95": interval(values[name].to_numpy())}
                        for name in METRICS}
            for recipe_id, values in frame.groupby("recipe_id")}
    comparisons = []
    if selected_group:
        comparisons.append(compare(group, selected_group, "B02"))
        comparisons.append(compare(group, selected_group, "S00"))
    if selected_fusion:
        comparisons.append(compare(fusion, selected_fusion, "F_EQ"))
    for candidate in ("B01", "B02", "B03", "B04"):
        comparisons.append(compare(group, candidate, "B02"))
    distance = pd.DataFrame(distance_rows(group_run, group, "group") +
                            distance_rows(fusion_run, fusion, "fusion"))
    distance.to_csv(OUT / "confirmation_distance_per_seed.csv", index=False)
    distance.groupby(["category", "recipe_id", "distance_band"]).agg(
        mean_n_test=("n_test", "mean"), evaluable_seeds=("spearman", "count"),
        mean_spearman=("spearman", "mean"), mean_top10_recall=("top10_recall", "mean"),
        mean_best10_regret=("best10_regret", "mean")).reset_index().to_csv(
            OUT / "confirmation_distance_summary.csv", index=False)
    group_cost = {name: {"median_fit_seconds": float(rows.fit_seconds.median()),
                         "median_group_selection_seconds": float(rows.group_selection_seconds.median()),
                         "median_assembly_predict_seconds": float((rows.feature_assembly_seconds +
                                                                     rows.predict_seconds).median())}
                  for name, rows in group.groupby("recipe_id")}
    fusion_cost = {name: {"median_member_fit_seconds": float(rows.member_fit_seconds.median()),
                          "median_weight_selection_seconds": float(rows.weight_selection_seconds.median()),
                          "median_assembly_predict_seconds": float(
                              rows.member_assembly_predict_seconds.median())}
                   for name, rows in fusion.groupby("recipe_id")}
    result = {"status": "PASS", "confirmation_seeds": 100,
              "selected_group_recipe": selected_group,
              "selected_fusion_recipe": selected_fusion,
              "means": summaries, "comparisons": comparisons,
              "group_cost": group_cost, "fusion_cost": fusion_cost}
    (OUT / "confirmation_summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": result["status"], "comparisons": comparisons}, ensure_ascii=False))


if __name__ == "__main__":
    main()
