"""Frozen fifth-round paired outcomes, distance strata, costs and promotion."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "evidence/surrogate_round5_20261024/runs"
OUT = ROOT / "reports/surrogate_round5_20261024"
PLAN = ROOT / "configs/experiments/surrogate_round5_20261024/frozen_plan.json"
RUNS = {"random": "surrogate_round5_development_random_20261024",
        "motif": "surrogate_round5_development_motif_20261024"}
METRICS = ("best10_regret", "spearman", "top10_recall", "mae", "rmse")


def paired(frame: pd.DataFrame, candidate: str, baseline: str,
           alpha: float = .025) -> dict:
    a = frame.loc[frame.recipe_id.eq(candidate)].set_index("seed").sort_index()
    b = frame.loc[frame.recipe_id.eq(baseline)].set_index("seed").sort_index()
    assert len(a) == len(b) and a.index.equals(b.index)
    result = {"candidate": candidate, "baseline": baseline, "seeds": len(a)}
    for metric in METRICS:
        if metric not in a or a[metric].isna().all():
            continue
        sign = -1 if metric in ("best10_regret", "mae", "rmse") else 1
        delta = sign * (a[metric].to_numpy() - b[metric].to_numpy())
        assert np.isfinite(delta).all()
        rng = np.random.default_rng(20261024)
        means = rng.choice(delta, size=(10000, len(delta)), replace=True).mean(axis=1)
        result[metric] = {"mean_benefit": float(delta.mean()),
                          "ci": [float(x) for x in np.quantile(means,
                                  [alpha / 2, 1 - alpha / 2])],
                          "wins": int((delta > 1e-12).sum()),
                          "ties": int((np.abs(delta) <= 1e-12).sum()),
                          "losses": int((delta < -1e-12).sum())}
    return result


def distance_score(frame: pd.DataFrame, energy: bool) -> dict:
    if len(frame) < 20 or frame.truth.nunique() <= 2 or frame.prediction.nunique() <= 1:
        return {metric: None for metric in METRICS}
    y = frame.truth.to_numpy(dtype=float)
    p = frame.prediction.to_numpy(dtype=float)
    ids = frame.canonical_index.to_numpy(dtype=int)
    top = max(1, int(np.ceil(len(frame) * .1)))
    yo = np.lexsort((ids, np.round(y, 12)))
    po = np.lexsort((ids, np.round(p, 12)))
    result = {"spearman": float(np.corrcoef(rankdata(y), rankdata(p))[0, 1]),
              "top10_recall": len(set(yo[:top]) & set(po[:top])) / top,
              "best10_regret": float(np.min(y[po[:10]]) - np.min(y)),
              "mae": None, "rmse": None}
    if energy:
        result["mae"] = float(np.abs(y - p).mean())
        result["rmse"] = float(np.sqrt(np.mean(np.square(y - p))))
    return result


def summarize(phase: str) -> dict:
    run_id = RUNS[phase]
    audit = json.loads((OUT / f"{run_id}_audit.json").read_text(encoding="utf-8"))
    assert audit["status"] == "PASS" and audit["prediction_files"] == 210
    run = EVIDENCE / run_id
    frame = pd.read_csv(run / "metrics.csv")
    comparisons = {candidate: paired(frame, candidate, "B") for candidate in ("L1", "L2")}
    means = {name: {metric: float(group[metric].mean()) if group[metric].notna().any() else None
                    for metric in METRICS}
             for name, group in frame.groupby("recipe_id")}
    costs = {}
    for name, group in frame.groupby("recipe_id"):
        if name == "F_EQ":
            costs[name] = {key: float(group[key].median()) for key in
                           ("member_fit_seconds", "member_preprocess_predict_seconds", "total_seconds")}
        else:
            costs[name] = {key: float(group[key].median()) for key in
                           ("preprocess_seconds", "fit_seconds", "predict_seconds", "total_seconds")}
            costs[name]["feature_columns"] = int(group.feature_columns.iloc[0])
    strata = []
    for seed in sorted(frame.seed.unique()):
        for row in frame.loc[frame.seed.eq(seed)].itertuples(index=False):
            pred = pd.read_csv(run / "checkpoints/cells" / row.prediction_file)
            for band, mask in (("1", pred.min_train_hamming.eq(1)),
                               ("2", pred.min_train_hamming.eq(2)),
                               ("3plus", pred.min_train_hamming.ge(3))):
                sub = pred.loc[mask]
                strata.append({"phase": phase, "seed": int(seed),
                               "recipe_id": row.recipe_id, "distance_band": band,
                               "n_test": len(sub),
                               **distance_score(sub, row.recipe_id != "F_EQ")})
    return {"run_id": run_id, "means": means, "comparisons": comparisons,
            "costs": costs, "strata": strata}


def passes(random: dict, motif: dict, cost: dict, gate: dict) -> bool:
    return bool(random["best10_regret"]["mean_benefit"] >= gate["random_mean_regret_benefit_at_least"]
                and random["best10_regret"]["ci"][0] > gate["adjusted_regret_interval_lower_above"]
                and random["spearman"]["mean_benefit"] >= gate["random_spearman_delta_at_least"]
                and random["top10_recall"]["mean_benefit"] >= gate["random_top10_recall_delta_at_least"]
                and motif["best10_regret"]["mean_benefit"] >= gate["motif_mean_regret_benefit_at_least"]
                and motif["spearman"]["mean_benefit"] >= gate["motif_spearman_delta_at_least"]
                and motif["top10_recall"]["mean_benefit"] >= gate["motif_top10_recall_delta_at_least"]
                and cost["candidate_fit_ratio"] <= gate["median_fit_time_ratio_at_most"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["development", "confirmation"])
    parser.add_argument("--candidate", choices=["L1", "L2"])
    args = parser.parse_args()
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    OUT.mkdir(parents=True, exist_ok=True)
    if args.mode == "development":
        random = summarize("random")
        motif = summarize("motif")
        pair_rows = []
        for phase in ("random", "motif"):
            frame = pd.read_csv(EVIDENCE / RUNS[phase] / "metrics.csv")
            baseline = frame.loc[frame.recipe_id.eq("B")].set_index("seed")
            for candidate in ("L1", "L2"):
                selected = frame.loc[frame.recipe_id.eq(candidate)].set_index("seed")
                for seed in sorted(baseline.index):
                    a, b = selected.loc[seed], baseline.loc[seed]
                    pair_rows.append({"phase": phase, "seed": int(seed), "candidate": candidate,
                                      "regret_benefit": float(b.best10_regret - a.best10_regret),
                                      "spearman_delta": float(a.spearman - b.spearman),
                                      "top10_recall_delta": float(a.top10_recall - b.top10_recall),
                                      "mae_benefit": float(b.mae - a.mae),
                                      "rmse_benefit": float(b.rmse - a.rmse),
                                      "fit_seconds_B": float(b.fit_seconds),
                                      "fit_seconds_candidate": float(a.fit_seconds)})
        pd.DataFrame(pair_rows).to_csv(OUT / "paired_per_seed.csv", index=False)
        strata = pd.DataFrame(random.pop("strata") + motif.pop("strata"))
        strata.to_csv(OUT / "distance_per_seed.csv", index=False)
        grouped = strata.groupby(["phase", "recipe_id", "distance_band"]).agg(
            mean_n_test=("n_test", "mean"), evaluable_seeds=("spearman", "count"),
            mean_spearman=("spearman", "mean"), mean_top10_recall=("top10_recall", "mean"),
            mean_best10_regret=("best10_regret", "mean"), mean_mae=("mae", "mean"),
            mean_rmse=("rmse", "mean")).reset_index()
        grouped.to_csv(OUT / "distance_summary.csv", index=False)
        decisions = {}
        for candidate in ("L1", "L2"):
            cost = {"candidate_fit_ratio": random["costs"][candidate]["fit_seconds"] /
                    random["costs"]["B"]["fit_seconds"]}
            decisions[candidate] = {"pass": passes(random["comparisons"][candidate],
                                                   motif["comparisons"][candidate],
                                                   cost, plan["promotion_gate"]), **cost}
        promoted = [c for c in ("L1", "L2") if decisions[c]["pass"]]
        promoted.sort(key=lambda c: (-round(random["comparisons"][c]["best10_regret"]["mean_benefit"], 12),
                                     random["costs"][c]["fit_seconds"], c))
        chosen = promoted[0] if promoted else None
        result = {"random": random, "motif": motif, "promotion": decisions,
                  "chosen_candidate": chosen,
                  "decision": "confirm_one_candidate" if chosen else "retain_fixed_B"}
        (OUT / "development_summary.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({"promotion": decisions, "chosen_candidate": chosen}, ensure_ascii=False))
    else:
        assert args.candidate
        run_id = "surrogate_round5_confirmation_random_20261024"
        audit = json.loads((OUT / f"{run_id}_audit.json").read_text(encoding="utf-8"))
        assert audit["status"] == "PASS" and audit["prediction_files"] == 600
        frame = pd.read_csv(EVIDENCE / run_id / "metrics.csv")
        comparison = paired(frame, args.candidate, "B", alpha=.05)
        means = {name: {m: (float(g[m].mean()) if g[m].notna().any() else None)
                        for m in METRICS} for name, g in frame.groupby("recipe_id")}
        fit_ratio = float(frame.loc[frame.recipe_id.eq(args.candidate), "fit_seconds"].median() /
                          frame.loc[frame.recipe_id.eq("B"), "fit_seconds"].median())
        gate = plan["confirmation_adoption"]
        adopt = (comparison["best10_regret"]["mean_benefit"] >= .3 and
                 comparison["best10_regret"]["ci"][0] > 0 and
                 comparison["spearman"]["mean_benefit"] >= -.01 and
                 comparison["top10_recall"]["mean_benefit"] >= -.02 and fit_ratio <= 4)
        result = {"candidate": args.candidate, "comparison": comparison,
                  "means": means, "median_fit_ratio": fit_ratio,
                  "adopt": bool(adopt), "decision": "adopt_new_loss" if adopt else "retain_fixed_B",
                  "frozen_rule": gate}
        (OUT / "confirmation_summary.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({"adopt": bool(adopt), "candidate": args.candidate}, ensure_ascii=False))


if __name__ == "__main__":
    main()
