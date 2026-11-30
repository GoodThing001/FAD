"""Summarize audited sixth-round runs under the frozen promotion rule."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PLAN = json.loads((ROOT / "configs/experiments/surrogate_round6_20261024/frozen_plan.json").read_text(encoding="utf-8"))
RUNS = ROOT / "evidence/surrogate_round6_20261024/runs"
OUT = ROOT / "reports/surrogate_round6_20261024"


def audited(run_id):
    path = OUT / f"{run_id}_audit.json"
    assert json.loads(path.read_text(encoding="utf-8"))["status"] == "PASS"
    return pd.read_csv(RUNS / run_id / "metrics.csv")


def interval(values, level, seed):
    array = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    samples = rng.choice(array, size=(10000, len(array)), replace=True).mean(axis=1)
    return [float(x) for x in np.quantile(samples, [(1 - level) / 2, (1 + level) / 2])]


def learning_summary(run_id):
    table = audited(run_id)
    means = table.groupby(["n_train", "recipe_id"], dropna=False).agg(
        n_seeds=("seed", "nunique"), spearman=("spearman", "mean"),
        top10_recall=("top10_recall", "mean"), best10_regret=("best10_regret", "mean"),
        mae=("mae", "mean"), rmse=("rmse", "mean"),
        selected_feature_columns=("selected_feature_columns", "median"),
        preprocess_seconds=("preprocess_seconds", "median"),
        fit_seconds=("fit_seconds", "median"),
        predict_seconds=("predict_seconds", "median")).reset_index()
    means.to_csv(OUT / "learning_curve_summary.csv", index=False)
    return means.to_dict("records")


def final_table(run_id):
    table = audited(run_id)
    assert set(table.batch) == {1, 2, 3, 4, 5}
    final = table[table.batch == 5].copy()
    costs = table.groupby(["seed", "strategy"]).total_seconds.sum().rename("five_batch_seconds")
    final = final.join(costs, on=["seed", "strategy"])
    return table, final


def paired(final, candidate, level, bootstrap_seed):
    base = final[final.strategy == "random"].set_index("seed").sort_index()
    test = final[final.strategy == candidate].set_index("seed").sort_index()
    assert base.index.equals(test.index)
    benefit = base.discovery_regret.to_numpy() - test.discovery_regret.to_numpy()
    recall = test.pool_top10_recall.to_numpy() - base.pool_top10_recall.to_numpy()
    rank = test.holdout_spearman.to_numpy() - base.holdout_spearman.to_numpy()
    cost = test.five_batch_seconds.to_numpy() / base.five_batch_seconds.to_numpy()
    positive = np.sort(benefit[benefit > 1e-12])[::-1]
    top_six = float(np.sum(positive[:6]))
    return {"candidate": candidate, "n_seeds": len(benefit),
            "mean_regret_benefit": float(np.mean(benefit)),
            "median_regret_benefit": float(np.median(benefit)),
            "regret_benefit_ci": interval(benefit, level, bootstrap_seed),
            "win_tie_loss": [int(np.sum(benefit > 1e-12)),
                             int(np.sum(np.abs(benefit) <= 1e-12)),
                             int(np.sum(benefit < -1e-12))],
            "mean_pool_top10_recall_delta": float(np.mean(recall)),
            "mean_holdout_spearman_delta": float(np.mean(rank)),
            "median_five_batch_cost_ratio": float(np.median(cost)),
            "top_six_positive_benefit_sum": top_six,
            "top_six_share_of_positive_benefits":
                top_six / float(np.sum(positive)) if len(positive) else None,
            "top_six_share_of_net_mean_numerator":
                top_six / float(np.sum(benefit)) if abs(float(np.sum(benefit))) > 1e-12 else None,
            "per_seed_benefit": dict(zip(map(str, base.index), map(float, benefit)))}


def pair_secondary(final, candidate, baseline):
    a = final[final.strategy == baseline].set_index("seed").sort_index()
    b = final[final.strategy == candidate].set_index("seed").sort_index()
    assert a.index.equals(b.index)
    d = a.discovery_regret.to_numpy() - b.discovery_regret.to_numpy()
    return {"candidate": candidate, "baseline": baseline,
            "mean_regret_benefit": float(np.mean(d)),
            "median_regret_benefit": float(np.median(d)),
            "descriptive_ci95": interval(d, .95, 20261025),
            "win_tie_loss": [int(np.sum(d > 1e-12)),
                             int(np.sum(np.abs(d) <= 1e-12)),
                             int(np.sum(d < -1e-12))]}


def development():
    learning = learning_summary("surrogate_round6_development_learning_20261024")
    table, final = final_table("surrogate_round6_development_replay_20261024")
    table.groupby(["batch", "strategy"]).agg(
        n_seeds=("seed", "nunique"), regret=("discovery_regret", "mean"),
        cumulative_best=("cumulative_best_gbsa", "mean"),
        pool_top10_recall=("pool_top10_recall", "mean"),
        holdout_spearman=("holdout_spearman", "mean"),
        holdout_top10_recall=("holdout_top10_recall", "mean"),
        holdout_best10_regret=("holdout_best10_regret", "mean"),
        holdout_mae=("holdout_mae", "mean"),
        holdout_rmse=("holdout_rmse", "mean"),
        mean_query_distance=("batch_mean_distance_to_known", "mean"),
        first_fragment_coverage=("batch_distinct_first_fragments", "mean"),
        novel_first_fragment_coverage=("batch_novel_first_fragments", "mean"),
        batch_seconds=("total_seconds", "median")).reset_index().to_csv(
            OUT / "discovery_curve_summary.csv", index=False)
    final.to_csv(OUT / "replay_final_per_seed.csv", index=False)
    compares = {p: paired(final, p, .975, 20261024)
                for p in ("greedy", "greedy_diverse")}
    gate = PLAN["promotion_gate"]
    pass_gate = {}
    for policy, c in compares.items():
        pass_gate[policy] = bool(
            c["mean_regret_benefit"] >= gate["mean_regret_benefit_at_least"] and
            c["regret_benefit_ci"][0] > gate["adjusted_ci_lower_above"] and
            c["mean_pool_top10_recall_delta"] >= gate["top10_recall_delta_at_least"] and
            c["mean_holdout_spearman_delta"] >= gate["holdout_spearman_delta_at_least"] and
            c["median_five_batch_cost_ratio"] <= gate["median_total_cost_ratio_at_most"] and
            c["win_tie_loss"][0] > c["win_tie_loss"][2])
    passing = [p for p in compares if pass_gate[p]]
    promoted = None
    if passing:
        best = max(compares[p]["mean_regret_benefit"] for p in passing)
        tied = [p for p in passing if best - compares[p]["mean_regret_benefit"] <= 1e-12]
        best_recall = max(compares[p]["mean_pool_top10_recall_delta"] for p in tied)
        tied = [p for p in tied if best_recall - compares[p]["mean_pool_top10_recall_delta"] <= 1e-12]
        lowest_cost = min(compares[p]["median_five_batch_cost_ratio"] for p in tied)
        tied = [p for p in tied if compares[p]["median_five_batch_cost_ratio"] - lowest_cost <= 1e-12]
        promoted = "greedy" if "greedy" in tied else tied[0]
    result = {"status": "DEVELOPMENT_COMPLETE", "learning": learning,
              "comparisons": compares, "secondary": pair_secondary(final, "greedy_diverse", "greedy"),
              "promotion_gate_pass": pass_gate, "promoted": promoted,
              "baseline_final_means": final.groupby("strategy")[
                  ["discovery_regret", "pool_top10_recall", "holdout_spearman",
                   "five_batch_seconds"]].mean().to_dict("index")}
    (OUT / "development_summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2),
                                                     encoding="utf-8")
    print(json.dumps({"promotion": promoted, "gate": pass_gate,
                      "comparisons": {k: {"mean": v["mean_regret_benefit"],
                                          "ci": v["regret_benefit_ci"]}
                                      for k, v in compares.items()}}, ensure_ascii=False))


def confirmation(run_id):
    table, final = final_table(run_id)
    candidate = next(p for p in final.strategy.unique() if p != "random")
    compare = paired(final, candidate, .95, 20261026)
    gate = PLAN["promotion_gate"]
    adopt = bool(compare["mean_regret_benefit"] >= gate["mean_regret_benefit_at_least"] and
                 compare["regret_benefit_ci"][0] > 0 and
                 compare["mean_pool_top10_recall_delta"] >= gate["top10_recall_delta_at_least"] and
                 compare["mean_holdout_spearman_delta"] >= gate["holdout_spearman_delta_at_least"] and
                 compare["median_five_batch_cost_ratio"] <= gate["median_total_cost_ratio_at_most"] and
                 compare["win_tie_loss"][0] > compare["win_tie_loss"][2])
    table.groupby(["batch", "strategy"]).agg(
        n_seeds=("seed", "nunique"), regret=("discovery_regret", "mean"),
        cumulative_best=("cumulative_best_gbsa", "mean"),
        pool_top10_recall=("pool_top10_recall", "mean"),
        holdout_spearman=("holdout_spearman", "mean"),
        holdout_top10_recall=("holdout_top10_recall", "mean"),
        holdout_best10_regret=("holdout_best10_regret", "mean"),
        holdout_mae=("holdout_mae", "mean"),
        holdout_rmse=("holdout_rmse", "mean"),
        mean_query_distance=("batch_mean_distance_to_known", "mean"),
        novel_first_fragment_coverage=("batch_novel_first_fragments", "mean"),
        batch_seconds=("total_seconds", "median")).reset_index().to_csv(
            OUT / "confirmation_discovery_curve.csv", index=False)
    final.to_csv(OUT / "confirmation_final_per_seed.csv", index=False)
    result = {"status": "CONFIRMATION_COMPLETE", "candidate": candidate,
              "paired": compare, "adopt_strategy": adopt,
              "final_means": final.groupby("strategy")[
                  ["discovery_regret", "pool_top10_recall", "holdout_spearman",
                   "holdout_top10_recall", "holdout_best10_regret", "holdout_mae",
                   "holdout_rmse", "five_batch_seconds"]].mean().to_dict("index")}
    (OUT / "confirmation_summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2),
                                                      encoding="utf-8")
    print(json.dumps({"candidate": candidate, "adopt": adopt,
                      "mean": compare["mean_regret_benefit"],
                      "ci": compare["regret_benefit_ci"]}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["development", "confirmation"])
    parser.add_argument("--run-id")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    development() if args.mode == "development" else confirmation(args.run_id)
