"""Apply the frozen paired promotion gates to independently audited round-eight runs."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, rankdata


ROOT = Path(__file__).resolve().parents[1]
RUNDIR = ROOT / "evidence/spearman_round8_20261024/runs"
REPORT = ROOT / "reports/spearman_round8_20261024"
PLAN = json.loads((ROOT / "configs/experiments/spearman_round8_20261024/frozen_plan.json").read_text(encoding="utf-8"))
FAMILIES = ("G_GROUP", "K_FRAG", "F_LOW_RANK")
DEV = {"random": "spearman_round8_development_random_v2_20261025",
       "motif": "spearman_round8_development_motif_v2_20261025"}


def bootstrap(values: np.ndarray, level: float, seed: int = 20261024) -> list[float]:
    rng = np.random.default_rng(seed)
    means = np.mean(values[rng.integers(0, len(values), size=(20000, len(values)))], axis=1)
    tail = (1-level)/2
    return [float(np.quantile(means, tail)), float(np.quantile(means, 1-tail))]


def paired(frame: pd.DataFrame, candidate: str, control: str, field: str, level: float) -> dict:
    table = frame.pivot(index="seed", columns="recipe_id", values=field)
    delta = (table[candidate]-table[control]).to_numpy(dtype=float)
    return {"mean": float(delta.mean()), "median": float(np.median(delta)),
            "ci": bootstrap(delta, level), "wins": int(np.sum(delta>1e-12)),
            "ties": int(np.sum(np.abs(delta)<=1e-12)), "losses": int(np.sum(delta< -1e-12))}


def one_phase(run_id: str, phase: str) -> tuple[pd.DataFrame, dict]:
    audit = json.loads((REPORT / f"{run_id}_audit.json").read_text(encoding="utf-8"))
    if audit["status"] != "PASS":
        raise ValueError(f"incomplete audit: {run_id}")
    table = pd.read_csv(RUNDIR / run_id / "metrics.csv")
    if set(table.status) != {"PASS"}:
        raise ValueError(f"failed cell: {run_id}")
    expected = PLAN["splits"]["development_"+phase]
    if set(table.seed) != set(range(expected["start"], expected["start"]+expected["count"])):
        raise ValueError(f"seed mismatch: {run_id}")
    output = {"run_id": run_id, "n_seeds": int(table.seed.nunique()), "families": {}}
    for family in FAMILIES:
        rows = table[table.recipe_id == family]
        fusion = table[table.recipe_id == "B_FUSION"]
        ratio = (rows.set_index("seed").total_seconds / fusion.set_index("seed").total_seconds).sort_index()
        result = {"spearman_vs_fusion": paired(table, family, "B_FUSION", "spearman", 1-0.05/3),
                  "spearman_vs_xgb": paired(table, family, "B_XGB", "spearman", .95),
                  "top10_vs_fusion": paired(table, family, "B_FUSION", "top10_recall", .95),
                  "regret_increase_vs_fusion": paired(table, family, "B_FUSION", "best10_regret", .95),
                  "median_seedwise_total_cost_ratio": float(ratio.median()),
                  "median_candidate_total_seconds": float(rows.total_seconds.median()),
                  "median_fusion_total_seconds": float(fusion.total_seconds.median()),
                  "median_feature_seconds": float(rows.feature_seconds.median()),
                  "median_inner_search_seconds": float(rows.inner_search_seconds.median()),
                  "median_final_fit_predict_seconds": float(rows.final_fit_predict_seconds.median()),
                  "median_batch_prediction_seconds": float(rows.prediction_seconds.median())}
        output["families"][family] = result
    return table, output


def distance_strata(run_id: str, phase: str) -> list[dict]:
    run = RUNDIR / run_id
    cells = run / "checkpoints/cells"
    configs = json.loads((run / "config.json").read_text(encoding="utf-8"))["arguments"]
    records = []
    for seed in range(configs["seed-start"], configs["seed-start"]+configs["seeds"]):
        for recipe in ("B_XGB", "B_FUSION") + FAMILIES:
            pred = pd.read_csv(cells / f"{phase}_{seed}_{recipe}.csv")
            for name, selected in (("1", pred.min_train_hamming == 1),
                                   ("2", pred.min_train_hamming == 2),
                                   (">=3", pred.min_train_hamming >= 3)):
                subset = pred[selected]
                if len(subset)<20:
                    continue
                p, y = subset.prediction.to_numpy(), subset.truth.to_numpy()
                value = 0.0 if np.ptp(p)==0 or np.ptp(y)==0 else float(pearsonr(rankdata(y), rankdata(p))[0])
                records.append({"seed": seed, "phase": phase, "recipe_id": recipe,
                                "distance": name, "n": len(subset), "spearman": value})
    return records


def main() -> None:
    REPORT.mkdir(parents=True, exist_ok=True)
    tables = {}
    phases = {}
    for phase, run_id in DEV.items():
        tables[phase], phases[phase] = one_phase(run_id, phase)
    gate = PLAN["development_promotion_gate"]
    decisions = {}
    for family in FAMILIES:
        random = phases["random"]["families"][family]
        motif = phases["motif"]["families"][family]
        delta = random["spearman_vs_fusion"]
        wins = delta["wins"]/phases["random"]["n_seeds"]
        checks = {
            "random_mean_delta": delta["mean"] >= gate["random_mean_delta_spearman_vs_fusion_at_least"],
            "adjusted_ci_lower": delta["ci"][0] > gate["random_adjusted_ci_lower_above"],
            "win_fraction": wins >= gate["random_win_fraction_vs_fusion_at_least"],
            "vs_xgb": random["spearman_vs_xgb"]["mean"] >= gate["random_mean_delta_spearman_vs_xgb_at_least"],
            "random_top10": random["top10_vs_fusion"]["mean"] >= gate["random_top10_recall_delta_vs_fusion_at_least"],
            "random_regret": random["regret_increase_vs_fusion"]["mean"] <= gate["random_best10_regret_increase_vs_fusion_at_most"],
            "motif_spearman": motif["spearman_vs_fusion"]["mean"] >= gate["motif_mean_delta_spearman_vs_fusion_at_least"],
            "motif_top10": motif["top10_vs_fusion"]["mean"] >= gate["motif_top10_recall_delta_vs_fusion_at_least"],
            "motif_regret": motif["regret_increase_vs_fusion"]["mean"] <= gate["motif_best10_regret_increase_vs_fusion_at_most"],
            "cost_ratio": random["median_seedwise_total_cost_ratio"] <= gate["median_total_cost_ratio_vs_fusion_at_most"],
            "prediction_time": random["median_batch_prediction_seconds"] <= gate["median_batch_prediction_seconds_for_test_fold_at_most"],
        }
        decisions[family] = {"checks": checks, "pass": all(checks.values()),
                             "random_win_fraction": wins}
    passing = [family for family in FAMILIES if decisions[family]["pass"]]
    promoted = sorted(passing, key=lambda family: (
        -phases["random"]["families"][family]["spearman_vs_fusion"]["mean"],
        phases["random"]["families"][family]["median_candidate_total_seconds"],
        FAMILIES.index(family)))[0] if passing else None
    strata = distance_strata(DEV["random"], "random") + distance_strata(DEV["motif"], "motif")
    pd.DataFrame(strata).to_csv(REPORT / "distance_strata.csv", index=False)
    output = {"status": "DEVELOPMENT_AUDITED", "phases": phases, "decisions": decisions,
              "promoted_family": promoted,
              "cost_gate_definition": "median across paired random seeds of candidate total seconds / same-split fusion total seconds"}
    (REPORT / "development_analysis.json").write_text(json.dumps(output, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    paired_rows = []
    cost_rows = []
    for phase in ("random", "motif"):
        for family in FAMILIES:
            item = phases[phase]["families"][family]
            for endpoint in ("spearman_vs_fusion", "spearman_vs_xgb", "top10_vs_fusion", "regret_increase_vs_fusion"):
                paired_rows.append({"phase": phase, "family": family, "endpoint": endpoint,
                                    **{key: value for key, value in item[endpoint].items() if key != "ci"},
                                    "ci_lower": item[endpoint]["ci"][0], "ci_upper": item[endpoint]["ci"][1]})
            cost_rows.append({"phase": phase, "family": family,
                              **{key: item[key] for key in (
                                  "median_seedwise_total_cost_ratio", "median_candidate_total_seconds",
                                  "median_fusion_total_seconds", "median_feature_seconds",
                                  "median_inner_search_seconds", "median_final_fit_predict_seconds",
                                  "median_batch_prediction_seconds")}})
    pd.DataFrame(paired_rows).to_csv(REPORT / "development_paired.csv", index=False)
    pd.DataFrame(cost_rows).to_csv(REPORT / "development_cost.csv", index=False)
    print(json.dumps({"promoted_family": promoted, "decisions": decisions}, ensure_ascii=False))


if __name__ == "__main__":
    main()
