"""Summarize frozen round-two 100-seed candidates and matched controls."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.analyze_feature_round2_20261024 import ci, fused_prediction, score, strata_values


RUN_ID = "feature_round2_confirmation_20261024"
RUN = ROOT / "evidence/feature_round2_20261024/runs" / RUN_ID
OUT = ROOT / "reports/feature_round2_20261024"
METRICS = ("spearman", "top10_recall", "best10_regret")


def paired(candidate: str, baseline: str, metrics: pd.DataFrame) -> dict:
    c = metrics.loc[metrics.recipe_id.eq(candidate)].set_index("seed").sort_index()
    b = metrics.loc[metrics.recipe_id.eq(baseline)].set_index("seed").sort_index()
    assert c.index.equals(b.index) and len(c) == 100
    record = {"candidate": candidate, "baseline": baseline}
    for name in METRICS:
        difference = (b[name].to_numpy() - c[name].to_numpy() if name == "best10_regret"
                      else c[name].to_numpy() - b[name].to_numpy())
        record[name] = {"mean_benefit": float(difference.mean()), "ci95": ci(difference),
                        "wins": int(np.sum(difference > 1e-12)),
                        "ties": int(np.sum(np.abs(difference) <= 1e-12)),
                        "losses": int(np.sum(difference < -1e-12))}
    return record


def main() -> None:
    audit = json.loads((OUT / f"{RUN_ID}_prediction_audit.json").read_text(encoding="utf-8"))
    assert audit["status"] == "PASS" and (RUN / "DONE").is_file()
    config = json.loads((RUN / "config.json").read_text(encoding="utf-8"))
    ids = json.loads((ROOT / config["arguments"]["recipe-ids-file"]).read_text(encoding="utf-8"))
    metrics = pd.read_csv(RUN / "metrics.csv")
    assert len(metrics) == 100 * len(ids["recipe_ids"])
    means = []
    for recipe_id, group in metrics.groupby("recipe_id", sort=True):
        means.append({"recipe_id": recipe_id,
                      **{f"mean_{name}": float(group[name].mean()) for name in METRICS},
                      **{f"ci95_{name}": ci(group[name].to_numpy()) for name in METRICS},
                      "median_fit_seconds": float(group.fit_seconds.median()),
                      "median_assembly_plus_predict_seconds": float(
                          (group.feature_assembly_seconds + group.predict_seconds).median())})
    fusion_rows = []
    stratum_rows = []
    for seed, group in metrics.groupby("seed", sort=True):
        fusion = fused_prediction(RUN, group)
        fusion_rows.append({"seed": seed, "recipe_id": "FUSION", **score(
            fusion.truth.to_numpy(), fusion.prediction.to_numpy())})
        stratum_rows.extend(strata_values(fusion, seed, "FUSION", "confirmation"))
        for row in group.itertuples(index=False):
            prediction = pd.read_csv(RUN / "checkpoints/cells" / row.prediction_file)
            stratum_rows.extend(strata_values(prediction, seed, row.recipe_id, "confirmation"))
    fusion = pd.DataFrame(fusion_rows)
    fusion.to_csv(OUT / "confirmation_fusion_per_seed.csv", index=False)
    strata = pd.DataFrame(stratum_rows)
    strata.to_csv(OUT / "confirmation_distance_strata_per_seed.csv", index=False)
    stratum_summary = []
    for (recipe_id, band), group in strata.groupby(["recipe_id", "distance_band"], sort=True):
        record = {"recipe_id": recipe_id, "distance_band": band,
                  "mean_n_test": float(group.n_test.mean()),
                  "evaluable_seeds": int(group.spearman.notna().sum())}
        for name in METRICS:
            observed = group[name].dropna().to_numpy()
            record[f"mean_{name}"] = float(observed.mean()) if len(observed) else None
        stratum_summary.append(record)
    pd.DataFrame(stratum_summary).to_csv(OUT / "confirmation_distance_strata_summary.csv", index=False)
    means.append({"recipe_id": "FUSION",
                  **{f"mean_{name}": float(fusion[name].mean()) for name in METRICS},
                  **{f"ci95_{name}": ci(fusion[name].to_numpy()) for name in METRICS},
                  "median_fit_seconds": None, "median_assembly_plus_predict_seconds": None})
    pd.DataFrame(means).to_csv(OUT / "confirmation_metric_means.csv", index=False)
    joined = pd.concat([metrics[["seed", "recipe_id", *METRICS]], fusion], ignore_index=True)
    contrasts = [paired(entry["candidate"], entry["baseline"], metrics)
                 for entry in ids["promoted"]]
    contrasts += [paired("FUSION", baseline, joined)
                  for baseline in ("B01", "B02", "B03", "B04")]
    cost_paired = []
    for entry in ids["promoted"]:
        candidate, baseline = entry["candidate"], entry["baseline"]
        c = metrics.loc[metrics.recipe_id.eq(candidate)].set_index("seed").sort_index()
        b = metrics.loc[metrics.recipe_id.eq(baseline)].set_index("seed").sort_index()
        assert c.index.equals(b.index) and len(c) == 100
        c_serve = c.feature_assembly_seconds + c.predict_seconds
        b_serve = b.feature_assembly_seconds + b.predict_seconds
        exact_predictions = 0
        for seed in c.index:
            cp = pd.read_csv(RUN / "checkpoints/cells" / c.loc[seed, "prediction_file"])
            bp = pd.read_csv(RUN / "checkpoints/cells" / b.loc[seed, "prediction_file"])
            exact_predictions += int(np.array_equal(cp.prediction.to_numpy(), bp.prediction.to_numpy()))
        cost_paired.append({"candidate": candidate, "baseline": baseline,
                            "raw_feature_columns_candidate": int(c.raw_feature_columns.iloc[0]),
                            "raw_feature_columns_baseline": int(b.raw_feature_columns.iloc[0]),
                            "median_assembly_plus_prediction_saving_fraction": float(
                                1 - np.median((c_serve / b_serve).to_numpy())),
                            "median_fit_saving_fraction": float(
                                1 - np.median((c.fit_seconds / b.fit_seconds).to_numpy())),
                            "exactly_equal_predictions_on_100_seeds": exact_predictions})
    report = {"run_id": RUN_ID, "audit_status": "PASS", "seeds": 100,
              "promoted": ids["promoted"], "means": means, "paired": contrasts,
              "cost_paired": cost_paired,
              "distance_strata": ["confirmation_distance_strata_per_seed.csv",
                                  "confirmation_distance_strata_summary.csv"],
              "fusion_score_units": "ranking only; no energy MAE/RMSE"}
    (OUT / "confirmation_summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"recipes": len(means), "paired": len(contrasts),
                      "fusion_spearman": means[-1]["mean_spearman"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
