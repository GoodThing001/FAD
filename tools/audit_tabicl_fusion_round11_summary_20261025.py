"""Independently recompute corrected paired intervals, cost ratios and gates."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
ID="tabicl_fusion_round11_20261025";REPORT=ROOT/"reports"/ID/"execution"
plan=json.loads((ROOT/"configs/experiments"/ID/"frozen_plan.json").read_text(encoding="utf-8"))
metrics=pd.read_csv(REPORT/"independently_recomputed_metrics.csv",float_precision="round_trip")
pairs=pd.read_csv(REPORT/"paired_results.csv",float_precision="round_trip")
costs=pd.read_csv(REPORT/"paired_costs.csv",float_precision="round_trip")
decision=json.loads((REPORT/"stage_decision.json").read_text(encoding="utf-8"))
original=pd.concat([pd.read_csv(ROOT/f"evidence/{ID}/runs/{ID}_development_{phase}/metrics.csv",float_precision="round_trip") for phase in ("random","motif")])
assert len(metrics)==420 and len(pairs)==36 and pairs.primary.sum()==2
assert metrics.groupby(["phase","seed"]).size().eq(7).all()
for row in pairs.itertuples():
    pivot=metrics[metrics.phase==row.phase].pivot(index="seed",columns="recipe_id",values=row.metric).sort_index()
    delta=(pivot[row.candidate]-pivot[row.baseline]).to_numpy()
    assert len(delta)==30 and np.isfinite(delta).all()
    level=.975 if row.primary else .95
    assert row.confidence_level==level
    rng=np.random.default_rng(2026102511)
    means=delta[rng.integers(0,30,(20000,30))].mean(1)
    interval=np.quantile(means,[(1-level)/2,(1+level)/2])
    assert np.allclose(interval,[row.ci_low,row.ci_high],atol=1e-12)
    assert abs(row.mean-delta.mean())<1e-12 and abs(row.median-np.median(delta))<1e-12
    gain=-delta if row.metric=="best10_regret" else delta
    assert row.wins==int((gain>1e-12).sum()) and row.ties==int((abs(gain)<=1e-12).sum()) and row.losses==int((gain< -1e-12).sum())
for phase in ("random","motif"):
    pivot=original[original.phase==phase].pivot(index="seed",columns="recipe_id",values="total_seconds").sort_index()
    for candidate in ("F_TX","F_T3"):
        for reference in ("T_TABICL","B_FUSION","B_XGB"):
            saved=costs[(costs.phase==phase)&(costs.candidate==candidate)&(costs.baseline==reference)].sort_values("seed")
            assert len(saved)==30 and np.allclose(saved.ratio,(pivot[candidate]/pivot[reference]).to_numpy(),atol=1e-12)
rules=plan["development_gate"]
qualified=[]
for candidate,record in decision["candidates"].items():
    def comparison(phase,endpoint):return pairs[(pairs.phase==phase)&(pairs.candidate==candidate)&(pairs.baseline=="T_TABICL")&(pairs.metric==endpoint)].iloc[0]
    expected={"complete_and_audited":(1,">=",1),
        "random_spearman_gain":(comparison("random","spearman")["mean"],">=",rules["random_mean_paired_spearman_gain_vs_TabICL_min"]),
        "adjusted_ci_lower":(comparison("random","spearman").ci_low,">",rules["random_adjusted_ci_lower_gt"]),
        "random_spearman_win_fraction":(comparison("random","spearman").wins/30,">=",rules["random_wins_vs_TabICL_fraction_min"]),
        "random_top10_delta":(comparison("random","top10_recall")["mean"],">=",rules["random_mean_top10_recall_delta_vs_TabICL_min"]),
        "random_regret_increase":(comparison("random","best10_regret")["mean"],"<=",rules["random_mean_best10_regret_increase_vs_TabICL_max"])}
    for endpoint,key,op in (("spearman","motif_mean_spearman_delta_vs_TabICL_min",">="),("top10_recall","motif_mean_top10_recall_delta_vs_TabICL_min",">="),("best10_regret","motif_mean_best10_regret_increase_vs_TabICL_max","<=")):
        expected["motif_"+endpoint]=(comparison("motif",endpoint)["mean"],op,rules[key])
    ratio=costs[(costs.phase=="random")&(costs.candidate==candidate)&(costs.baseline=="B_FUSION")].ratio.median()
    warm=original[(original.phase=="random")&(original.recipe_id==candidate)].warm_full401_seconds.median()
    expected["median_complete_cost_ratio"]=(ratio,"<=",1.25);expected["median_full_warm401_seconds"]=(warm,"<=",10.)
    assert len(expected)==len(record["gates"])
    for row in record["gates"]:
        value,op,threshold=expected[row["criterion"]]
        assert abs(value-row["observed"])<1e-12 and row["threshold"]==threshold and row["operation"]==op
        passed=value>=threshold if op==">=" else value>threshold if op==">" else value<=threshold
        assert passed==row["pass"]
    current=metrics[(metrics.phase=="random")&(metrics.recipe_id==candidate)].spearman
    assert abs(current.mean()-record["random_mean_spearman"])<1e-12
    assert all(row["pass"] for row in record["gates"])==record["development_gates_pass"]
    is_qualified=record["development_gates_pass"] and current.mean()>=.60
    assert is_qualified==record["confirmation_eligible"]
    if is_qualified:qualified.append(candidate)
assert qualified==decision["eligible_workflows"]
assert not decision["confirmation_started"] and not decision["algorithm_stage_authorized"] and not decision["scheduled_monitoring_created"]
assert not list((ROOT/"evidence"/ID/"runs").glob("*confirmation*"))
result={"status":"PASS","adjusted_primary_comparisons":2,"paired_records":36,"paired_cost_records":360,
    "confidence_level":.975,"resamples":20000,"full_member_logical_costs":True,"eligibility_rules_verified":True,"confirmation_started":False}
(REPORT/"summary_audit.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
(REPORT/"COMPLETE.json").write_text(json.dumps({"status":decision["status"],"prediction_outputs":420,"independent_audit":"PASS","summary_audit":"PASS",
    "report":"docs/汇报/第十一轮TabICL与树模型互补融合实验报告_20261025.md","confirmation_started":False,"algorithm_stage_started":False,"scheduled_monitoring_created":False},ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
print(json.dumps(result))
