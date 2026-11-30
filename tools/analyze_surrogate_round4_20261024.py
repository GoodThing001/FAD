"""Frozen paired decisions, parameter stability, distance strata and costs."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "evidence/surrogate_round4_20261024/runs"
OUT = ROOT / "reports/surrogate_round4_20261024"
PLAN = ROOT / "configs/experiments/surrogate_round4_20261024/frozen_plan.json"
RUNS = {"random": "surrogate_round4_development_random_20261024",
        "motif": "surrogate_round4_development_motif_20261024"}
METRICS = ("spearman", "top10_recall", "best10_regret")


def paired(frame: pd.DataFrame, candidate: str, baseline: str, alpha: float = .025) -> dict:
    a = frame.loc[frame.recipe_id.eq(candidate)].set_index("seed").sort_index()
    b = frame.loc[frame.recipe_id.eq(baseline)].set_index("seed").sort_index()
    assert len(a) == len(b) and a.index.equals(b.index)
    result = {"candidate": candidate, "baseline": baseline, "seeds": len(a)}
    for metric in METRICS:
        sign = -1 if metric == "best10_regret" else 1
        delta = sign * (a[metric].to_numpy() - b[metric].to_numpy())
        rng = np.random.default_rng(20261024)
        means = rng.choice(delta, size=(10000, len(delta)), replace=True).mean(axis=1)
        result[metric] = {"mean_benefit": float(delta.mean()),
                          "ci97_5": [float(x) for x in np.quantile(means,
                                         [alpha / 2, 1 - alpha / 2])],
                          "wins": int((delta > 1e-12).sum()),
                          "ties": int((np.abs(delta) <= 1e-12).sum()),
                          "losses": int((delta < -1e-12).sum())}
    return result


def distance_score(frame: pd.DataFrame) -> dict:
    if len(frame) < 20 or frame.truth.nunique() <= 2 or frame.prediction.nunique() <= 1:
        return {metric: None for metric in METRICS}
    y = frame.truth.to_numpy()
    p = frame.prediction.to_numpy()
    ids = frame.canonical_index.to_numpy()
    top = max(1, int(np.ceil(len(frame) * .1)))
    yo = np.lexsort((ids, np.round(y, 12)))
    po = np.lexsort((ids, np.round(p, 12)))
    return {"spearman": float(np.corrcoef(rankdata(y), rankdata(p))[0, 1]),
            "top10_recall": len(set(yo[:top]) & set(po[:top])) / top,
            "best10_regret": float(np.min(y[po[:10]]) - np.min(y))}


def summarize(phase: str) -> dict:
    run_id = RUNS[phase]
    audit = json.loads((OUT / f"{run_id}_audit.json").read_text(encoding="utf-8"))
    assert audit["status"] == "PASS" and audit["prediction_files"] == 210
    run = EVIDENCE / run_id
    frame = pd.read_csv(run / "metrics.csv")
    comparisons = {name: paired(frame, candidate, base) for name, candidate, base in
                   (("T01-B02", "T01", "B02"), ("F_T-F_EQ", "F_T", "F_EQ"))}
    means = {name: {metric: float(group[metric].mean()) for metric in METRICS}
             for name, group in frame.groupby("recipe_id")}
    costs = {}
    for name, group in frame.groupby("recipe_id"):
        if name.startswith("F_"):
            costs[name] = {key: float(group[key].median()) for key in
                           ("member_fit_seconds", "member_preprocess_predict_seconds",
                            "inner_search_seconds", "fusion_seconds")}
        else:
            costs[name] = {key: float(group[key].median()) for key in
                           ("preprocess_seconds", "fit_seconds", "predict_seconds",
                            "inner_search_seconds", "total_seconds")}
            costs[name]["feature_columns"] = int(group.feature_columns.iloc[0])
    chosen = []
    strata = []
    for seed in sorted(frame.seed.unique()):
        record = json.loads((run / "checkpoints" / f"search_{seed}.json").read_text(encoding="utf-8"))
        chosen.append({"phase": phase, "seed": int(seed),
                       "selected_grid_index": int(record["selected_grid_index"]),
                       "search_seconds": float(record["search_seconds"]),
                       "best_inner_spearman": max(record["mean_inner_spearman"])})
        for row in frame.loc[frame.seed.eq(seed)].itertuples(index=False):
            pred = pd.read_csv(run / "checkpoints/cells" / row.prediction_file)
            for band, mask in (("1", pred.min_train_hamming.eq(1)),
                               ("2", pred.min_train_hamming.eq(2)),
                               ("3plus", pred.min_train_hamming.ge(3))):
                sub = pred.loc[mask]
                strata.append({"phase": phase, "seed": int(seed),
                               "recipe_id": row.recipe_id, "distance_band": band,
                               "n_test": len(sub), **distance_score(sub)})
    counts = pd.DataFrame(chosen).selected_grid_index.value_counts().sort_index()
    return {"run_id": run_id, "means": means, "comparisons": comparisons,
            "costs": costs, "selection_frequency": {str(k): int(v) for k, v in counts.items()},
            "chosen": chosen, "strata": strata}


def passes(random: dict, motif: dict, gate: dict) -> bool:
    r = random["spearman"]
    return bool(r["mean_benefit"] >= gate["mean_random_delta_spearman_at_least"]
                and r["ci97_5"][0] > gate["adjusted_interval_lower_above"]
                and r["wins"] / 30 >= gate["random_win_fraction_at_least"]
                and random["top10_recall"]["mean_benefit"] >= gate["random_top10_recall_delta_at_least"]
                and random["best10_regret"]["mean_benefit"] >= -gate["random_best10_regret_increase_at_most"]
                and motif["spearman"]["mean_benefit"] >= gate["motif_spearman_delta_at_least"]
                and motif["top10_recall"]["mean_benefit"] >= gate["motif_top10_recall_delta_at_least"]
                and motif["best10_regret"]["mean_benefit"] >= -gate["motif_best10_regret_increase_at_most"])


def main():
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    random = summarize("random")
    motif = summarize("motif")
    strata = pd.DataFrame(random.pop("strata") + motif.pop("strata"))
    strata.to_csv(OUT / "distance_per_seed.csv", index=False)
    grouped = strata.groupby(["phase", "recipe_id", "distance_band"]).agg(
        mean_n_test=("n_test", "mean"), evaluable_seeds=("spearman", "count"),
        mean_spearman=("spearman", "mean"), mean_top10_recall=("top10_recall", "mean"),
        mean_best10_regret=("best10_regret", "mean")).reset_index()
    grouped.to_csv(OUT / "distance_summary.csv", index=False)
    pd.DataFrame(random.pop("chosen") + motif.pop("chosen")).to_csv(
        OUT / "parameter_selection_per_seed.csv", index=False)
    gates = {name: passes(random["comparisons"][name], motif["comparisons"][name],
                          plan["promotion_gate"]) for name in plan["primary_comparisons"]}
    gates["F_T-F_EQ"] = gates["T01-B02"] and gates["F_T-F_EQ"]
    result = {"random": random, "motif": motif, "promotion_gates": gates,
              "confirmation_required": any(gates.values()),
              "decision": "confirm_full_nested_flow" if any(gates.values()) else "retain_fixed_models"}
    (OUT / "development_summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"gates": gates, "decision": result["decision"],
                      "random_spearman_effects": {key: random["comparisons"][key]["spearman"]
                                                   for key in gates}}, ensure_ascii=False))


if __name__ == "__main__":
    main()
