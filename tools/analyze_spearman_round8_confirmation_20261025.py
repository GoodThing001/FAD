"""Apply the frozen adoption gate to the one audited 100-seed confirmation."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/spearman_round8_20261024"
RUN_ID = "spearman_round8_confirmation_random_20261025"


def paired(table: pd.DataFrame, family: str, control: str, field: str) -> dict:
    pivot = table.pivot(index="seed", columns="recipe_id", values=field)
    delta = (pivot[family]-pivot[control]).to_numpy(dtype=float)
    rng = np.random.default_rng(20261024)
    means = np.mean(delta[rng.integers(0, len(delta), size=(20000, len(delta)))], axis=1)
    return {"mean": float(delta.mean()), "median": float(np.median(delta)),
            "ci": [float(np.quantile(means, .025)), float(np.quantile(means, .975))],
            "wins": int(np.sum(delta>1e-12)), "ties": int(np.sum(abs(delta)<=1e-12)),
            "losses": int(np.sum(delta< -1e-12))}


def main() -> None:
    audit = json.loads((REPORT / f"{RUN_ID}_audit.json").read_text(encoding="utf-8"))
    if audit["status"] != "PASS" or audit["seeds"] != 100:
        raise ValueError("confirmation audit incomplete")
    development = json.loads((REPORT / "development_analysis.json").read_text(encoding="utf-8"))
    family = development["promoted_family"]
    if not family or not development["decisions"][family]["pass"]:
        raise ValueError("candidate was not promoted")
    table = pd.read_csv(ROOT / "evidence/spearman_round8_20261024/runs" / RUN_ID / "metrics.csv")
    if len(table) != 500 or set(table.status) != {"PASS"}:
        raise ValueError("confirmation incomplete")
    plan = json.loads((ROOT / "configs/experiments/spearman_round8_20261024/frozen_plan.json").read_text(encoding="utf-8"))
    gate = plan["development_promotion_gate"]
    spearman = paired(table, family, "B_FUSION", "spearman")
    top = paired(table, family, "B_FUSION", "top10_recall")
    regret = paired(table, family, "B_FUSION", "best10_regret")
    pivot = table.pivot(index="seed", columns="recipe_id", values="total_seconds")
    ratio = (pivot[family]/pivot["B_FUSION"]).to_numpy()
    prediction = table[table.recipe_id == family].prediction_seconds.to_numpy()
    checks = {"mean_delta": spearman["mean"] >= .005,
              "ci_lower": spearman["ci"][0] > 0,
              "top10": top["mean"] >= gate["random_top10_recall_delta_vs_fusion_at_least"],
              "regret": regret["mean"] <= gate["random_best10_regret_increase_vs_fusion_at_most"],
              "cost_ratio": float(np.median(ratio)) <= gate["median_total_cost_ratio_vs_fusion_at_most"],
              "prediction_seconds": float(np.median(prediction)) <= gate["median_batch_prediction_seconds_for_test_fold_at_most"]}
    output = {"run_id": RUN_ID, "family": family, "spearman_vs_fusion": spearman,
              "top10_vs_fusion": top, "regret_increase_vs_fusion": regret,
              "median_seedwise_cost_ratio": float(np.median(ratio)),
              "median_batch_prediction_seconds": float(np.median(prediction)),
              "checks": checks, "adopt": all(checks.values())}
    (REPORT / "confirmation_analysis.json").write_text(json.dumps(output, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(output, ensure_ascii=False))


if __name__ == "__main__":
    main()
