"""Recompute the six primary intervals, seedwise costs and frozen decisions."""
from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
REPORT=ROOT/"reports/rnafm_round9_20261025"
RUNS=ROOT/"evidence/rnafm_round9_20261025/runs"


def require(condition,message):
    if not condition:
        raise AssertionError(message)


def same(a,b,label):
    require(np.allclose(a,b,atol=1e-12,rtol=1e-12),label)


def main():
    started=time.perf_counter()
    plan=json.loads((ROOT/"configs/experiments/rnafm_round9_20261025/frozen_plan.json").read_text(encoding="utf-8"))
    gates=plan["development_promotion_gate"]
    decision=json.loads((REPORT/"development_decision.json").read_text(encoding="utf-8"))
    pairs=pd.read_csv(REPORT/"development_paired.csv",float_precision="round_trip")
    published=pd.read_csv(REPORT/"cost_per_seed.csv",float_precision="round_trip")
    timing=pd.read_csv(RUNS/"rnafm_round9_20261025_timing_development/metrics.csv",float_precision="round_trip")
    extraction=pd.read_csv(RUNS/"rnafm_round9_20261025_cache/metrics.csv",float_precision="round_trip").set_index("encoder")
    tables={phase:pd.read_csv(RUNS/f"rnafm_round9_20261025_development_{phase}/metrics.csv",float_precision="round_trip") for phase in ("random","motif")}
    pivots={phase:{metric:table.pivot(index="seed",columns="recipe_id",values=metric)
        for metric in ("spearman","top10_recall","best10_regret")} for phase,table in tables.items()}
    ci={}
    require(len(pairs[pairs.primary])==6,"six primary comparisons")
    for arm,control in plan["evaluation"]["primary_comparisons"]:
        delta=(pivots["random"]["spearman"][arm]-pivots["random"]["spearman"][control]).to_numpy()
        rng=np.random.default_rng(plan["evaluation"]["multiplicity"]["rng_seed"])
        means=np.mean(delta[rng.integers(len(delta),size=(20000,len(delta)))],axis=1)
        alpha=.05/6
        interval=np.quantile(means,[alpha/2,1-alpha/2])
        row=pairs[(pairs.phase=="random")&(pairs.recipe_id==arm)&(pairs.control==control)&(pairs.metric=="spearman")]
        require(len(row)==1 and bool(row.iloc[0].primary),"primary comparison identity")
        row=row.iloc[0]
        same([row.mean_delta,row.median_delta,row.ci_lower,row.ci_upper],[delta.mean(),np.median(delta),*interval],"paired estimate/adjusted interval")
        require((row.wins,row.ties,row.losses)==(sum(delta>1e-12),sum(abs(delta)<=1e-12),sum(delta< -1e-12)),"paired outcomes")
        ci[(arm,control)]=interval
    audited_cost=0
    ratios={}
    for phase,table in tables.items():
        raw=table.set_index(["seed","recipe_id"])
        for entry in published[published.phase==phase].itertuples():
            row=raw.loc[(entry.seed,entry.recipe_id)]
            kind="pretrained" if "PT_" in entry.recipe_id else "random" if "RND_" in entry.recipe_id else None
            allocation=0.0 if kind is None else extraction.loc[kind,"total_seconds"]/60
            candidate=sum(row[key] for key in ("inner_search_seconds","feature_construction_seconds","final_transform_seconds","final_fit_seconds","prediction_seconds"))+allocation
            baseline=raw.loc[(entry.seed,"B_FUSION"),"total_seconds"]+raw.loc[(entry.seed,"H_P12"),"feature_construction_seconds"]
            same([entry.total_amortized_seconds,entry.fusion_total_complete_seconds,entry.seedwise_cost_ratio],
                 [candidate,baseline,candidate/baseline],"same-seed complete cost ratio")
            ratios[(phase,entry.seed,entry.recipe_id)]=candidate/baseline
            audited_cost+=1
    computed={}
    for arm in gates["eligible_arms"]:
        controls=["H_P12",arm.replace("_PT_","_RND_"),"B_FUSION"]
        def change(phase,metric,control):
            return pivots[phase][metric][arm]-pivots[phase][metric][control]
        ratio=np.median([ratios[("random",seed,arm)] for seed in pivots["random"]["spearman"].index])
        warm=timing[timing.recipe_id==arm].warm_401_seconds.median()
        checks={
            "three_random_mean_gains":all(change("random","spearman",c).mean()>=gates["random_mean_delta_vs_each_of_H_P12_matched_random_and_fusion_at_least"] for c in controls),
            "three_adjusted_intervals":all(ci[(arm,c)][0]>gates["each_of_three_primary_adjusted_ci_lower_above"] for c in controls),
            "wins_vs_fusion":(change("random","spearman","B_FUSION")>1e-12).mean()>=gates["random_win_fraction_vs_fusion_at_least"],
            "nondegradation_vs_XGB":change("random","spearman","B_XGB").mean()>=gates["random_mean_delta_vs_B_XGB_at_least"],
            "random_top10":all(change("random","top10_recall",c).mean()>=gates["random_top10_delta_vs_H_P12_and_fusion_at_least"] for c in ("H_P12","B_FUSION")),
            "random_regret":all(change("random","best10_regret",c).mean()<=gates["random_regret_increase_vs_H_P12_and_fusion_at_most"] for c in ("H_P12","B_FUSION")),
            "motif_spearman":change("motif","spearman","B_FUSION").mean()>=gates["motif_spearman_delta_vs_fusion_at_least"],
            "motif_top10":change("motif","top10_recall","B_FUSION").mean()>=gates["motif_top10_delta_vs_fusion_at_least"],
            "motif_regret":change("motif","best10_regret","B_FUSION").mean()<=gates["motif_regret_increase_vs_fusion_at_most"],
            "cost_ratio":ratio<=gates["median_seedwise_amortized_total_cost_ratio_vs_fusion_at_most"],
            "uncached_inference":warm<=gates["median_new_401_candidate_warm_end_to_end_seconds_at_most"]}
        checks={name:bool(value) for name,value in checks.items()}
        require(checks==decision["decisions"][arm]["checks"],"frozen gates")
        require(all(checks.values())==decision["decisions"][arm]["pass"],"whole workflow decision")
        same(ratio,decision["phase_results"]["random"][arm]["median_seedwise_cost_ratio"],"median of seedwise ratios")
        computed[arm]=all(checks.values())
    require((decision["promoted_workflow"] is None)==(not any(computed.values())),"promotion/stop decision")
    result={"status":"PASS","primary_comparisons":6,"seedwise_cost_records":audited_cost,
        "frozen_workflow_decisions":computed,"cost_statistic":"median of paired per-seed ratios",
        "audit_seconds":time.perf_counter()-started,"model_refits":0}
    (REPORT/"summary_audit.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result))


if __name__=="__main__":
    main()
