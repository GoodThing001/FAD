"""Apply frozen seventh-round paired comparisons after prediction audit."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PLAN = json.loads((ROOT / "configs/experiments/surrogate_round7_20261024/frozen_plan.json").read_text(encoding="utf-8"))
RUNS = ROOT / "evidence/surrogate_round7_20261024/runs"
OUT = ROOT / "reports/surrogate_round7_20261024"


def interval(values, level: float, seed: int):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    draws = rng.choice(values, size=(10000, len(values)), replace=True).mean(axis=1)
    return [float(v) for v in np.quantile(draws, [(1 - level) / 2, (1 + level) / 2])]


def audited(run_id: str) -> pd.DataFrame:
    audit = json.loads((OUT / f"{run_id}_audit.json").read_text(encoding="utf-8"))
    assert audit["status"] == "PASS" and audit["run_id"] == run_id
    return pd.read_csv(RUNS / run_id / "metrics.csv")


def tables(run_id: str):
    all_rows = audited(run_id)
    assert set(all_rows.batch) == {1, 2, 3, 4, 5}
    per_arm = all_rows.assign(
        selection_seconds=all_rows[
            [f"selection_{stage}_seconds" for stage in ("preprocess", "fit", "predict")]
        ].sum(axis=1) + all_rows.policy_select_seconds,
        feedback_seconds=all_rows[
            [f"feedback_{stage}_seconds" for stage in ("preprocess", "fit", "predict")]
        ].sum(axis=1))
    per_arm["selection_feedback_seconds"] = per_arm.selection_seconds + per_arm.feedback_seconds
    costs = per_arm.groupby(["seed", "arm"]).agg(
        selection_seconds=("selection_seconds", "sum"),
        feedback_seconds=("feedback_seconds", "sum"),
        selection_feedback_seconds=("selection_feedback_seconds", "sum"),
        final_evaluation_seconds=("evaluation_fit_seconds", "sum"),
        total_seconds=("total_seconds", "sum")).reset_index()
    # The evaluation category includes preprocessing and prediction as well as fitting.
    costs["final_evaluation_seconds"] = per_arm.groupby(["seed", "arm"])[
        ["evaluation_preprocess_seconds", "evaluation_fit_seconds",
         "evaluation_predict_seconds"]].sum().sum(axis=1).to_numpy()
    final = per_arm[per_arm.batch == 5].merge(costs, on=["seed", "arm"],
                                               suffixes=("_batch", ""))
    curve = per_arm.groupby(["batch", "arm"]).agg(
        n_seeds=("seed", "nunique"),
        mean_discovery_regret=("discovery_regret", "mean"),
        median_discovery_regret=("discovery_regret", "median"),
        mean_pool_top10_recall=("pool_top10_recall", "mean"),
        mean_cumulative_best=("cumulative_best_gbsa", "mean"),
        mean_distance_to_known=("batch_mean_distance_to_known", "mean"),
        mean_distinct_first_fragments=("batch_distinct_first_fragments", "mean"),
        median_batch_seconds=("total_seconds", "median")).reset_index()
    return per_arm, final, curve


def paired(final: pd.DataFrame, baseline: str, candidate: str, level: float,
           bootstrap_seed: int):
    a = final[final.arm == baseline].set_index("seed").sort_index()
    b = final[final.arm == candidate].set_index("seed").sort_index()
    assert a.index.equals(b.index)
    benefit = a.discovery_regret.to_numpy(float) - b.discovery_regret.to_numpy(float)
    recall = b.pool_top10_recall.to_numpy(float) - a.pool_top10_recall.to_numpy(float)
    rank = b.holdout_spearman.to_numpy(float) - a.holdout_spearman.to_numpy(float)
    hold_recall = b.holdout_top10_recall.to_numpy(float) - a.holdout_top10_recall.to_numpy(float)
    ratio = b.selection_feedback_seconds.to_numpy(float) / a.selection_feedback_seconds.to_numpy(float)
    positive = np.sort(benefit[benefit > 1e-12])[::-1]
    top_six = float(positive[:6].sum())
    return {"baseline": baseline, "candidate": candidate, "n_seeds": len(benefit),
            "mean_regret_benefit": float(benefit.mean()),
            "median_regret_benefit": float(np.median(benefit)),
            "regret_benefit_ci": interval(benefit, level, bootstrap_seed),
            "win_tie_loss": [int((benefit > 1e-12).sum()),
                             int((np.abs(benefit) <= 1e-12).sum()),
                             int((benefit < -1e-12).sum())],
            "mean_pool_top10_recall_delta": float(recall.mean()),
            "mean_final_holdout_spearman_delta": float(rank.mean()),
            "mean_final_holdout_top10_recall_delta": float(hold_recall.mean()),
            "median_selection_feedback_cost_ratio": float(np.median(ratio)),
            "top_six_positive_benefit_sum": top_six,
            "top_six_share_of_positive_benefits": top_six / float(positive.sum()) if len(positive) else None,
            "top_six_share_of_net_benefit": top_six / float(benefit.sum()) if abs(float(benefit.sum())) > 1e-12 else None,
            "per_seed_benefit": dict(zip(map(str, a.index), map(float, benefit)))}


def summary(run_id: str, phase: str):
    OUT.mkdir(parents=True, exist_ok=True)
    rows, final, curve = tables(run_id)
    final.to_csv(OUT / f"{phase}_final_per_seed.csv", index=False)
    curve.to_csv(OUT / f"{phase}_discovery_curve.csv", index=False)
    final.groupby("arm").agg(
        n_seeds=("seed", "nunique"),
        mean_regret=("discovery_regret", "mean"),
        median_regret=("discovery_regret", "median"),
        mean_pool_top10_recall=("pool_top10_recall", "mean"),
        mean_holdout_spearman=("holdout_spearman", "mean"),
        mean_holdout_top10_recall=("holdout_top10_recall", "mean"),
        mean_holdout_best10_regret=("holdout_best10_regret", "mean"),
        mean_holdout_mae=("holdout_mae", "mean"),
        mean_holdout_rmse=("holdout_rmse", "mean"),
        median_selection_seconds=("selection_seconds", "median"),
        median_feedback_seconds=("feedback_seconds", "median"),
        median_selection_feedback_seconds=("selection_feedback_seconds", "median"),
        median_final_evaluation_seconds=("final_evaluation_seconds", "median"),
        median_total_seconds=("total_seconds", "median")).reset_index().to_csv(
            OUT / f"{phase}_arm_summary.csv", index=False)
    level = .975 if phase == "development" else .95
    compares = {"feedback_B_vs_C": paired(final, "C_xgb_static", "B_xgb_dynamic",
                                           level, 20261024),
                "proxy_D_vs_B": paired(final, "B_xgb_dynamic", "D_rf_dynamic",
                                       level, 20261025)} if phase == "development" else {
        "proxy_D_vs_B": paired(final, "B_xgb_dynamic", "D_rf_dynamic", level, 20261026)}
    gate = PLAN["development_rf_promotion_gate"]
    c = compares["proxy_D_vs_B"]
    passed = bool(c["mean_regret_benefit"] >= gate["mean_regret_benefit_at_least"] and
                  c["regret_benefit_ci"][0] > gate["adjusted_ci_lower_above"] and
                  c["mean_pool_top10_recall_delta"] >= gate["pool_top10_recall_delta_at_least"] and
                  c["mean_final_holdout_spearman_delta"] >= gate["final_common_xgb_holdout_spearman_delta_at_least"] and
                  c["mean_final_holdout_top10_recall_delta"] >= gate["final_common_xgb_holdout_top10_recall_delta_at_least"] and
                  c["median_selection_feedback_cost_ratio"] <= gate["median_selection_plus_feedback_cost_ratio_at_most"] and
                  c["win_tie_loss"][0] > c["win_tie_loss"][2])
    result = {"phase": phase, "run_id": run_id, "status": "COMPLETE",
              "all_prediction_query_audit": "PASS", "comparisons": compares,
              "rf_passed_frozen_gate": passed,
              "next_step": ("run_conditional_confirmation" if passed else "retain_B_xgb_dynamic")
              if phase == "development" else
              ("adopt_D_rf_dynamic" if passed else "retain_B_xgb_dynamic"),
              "external_validation": False}
    (OUT / f"{phase}_summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"phase": phase, "rf_passed": passed,
                      "feedback_mean": compares.get("feedback_B_vs_C", {}).get("mean_regret_benefit"),
                      "rf_mean": c["mean_regret_benefit"],
                      "rf_ci": c["regret_benefit_ci"]}, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["development", "confirmation"])
    parser.add_argument("run_id")
    args = parser.parse_args()
    summary(args.run_id, args.phase)
