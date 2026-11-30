"""Independent recomputation of the two adjusted comparisons and stage decision."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
REPORT=ROOT/"reports/tabicl_round10_20261025/execution"
plan=json.loads((ROOT/"configs/experiments/tabicl_round10_20261025/frozen_plan.json").read_text(encoding="utf-8"))
frame=pd.read_csv(REPORT/"independently_recomputed_metrics.csv",float_precision="round_trip")
paired=pd.read_csv(REPORT/"paired_results.csv",float_precision="round_trip")
cost=pd.read_csv(REPORT/"paired_costs.csv",float_precision="round_trip")
decision=json.loads((REPORT/"stage_decision.json").read_text(encoding="utf-8"))
assert len(frame)==300 and frame.groupby(["phase","seed"]).size().eq(5).all()
assert paired.primary.sum()==2 and np.all(paired[paired.primary].confidence_level==.975)
for record in paired.itertuples():
    current=frame[frame.phase==record.phase].pivot(index="seed",columns="recipe_id",values=record.metric).sort_index()
    difference=(current[record.candidate]-current[record.baseline]).to_numpy()
    assert len(difference)==30
    rng=np.random.default_rng(2026102510)
    means=difference[rng.integers(0,30,size=(20000,30))].mean(1)
    interval=np.quantile(means,[(1-record.confidence_level)/2,(1+record.confidence_level)/2])
    assert np.allclose([record.ci_low,record.ci_high],interval,atol=1e-12)
    assert abs(record.mean-difference.mean())<1e-12 and abs(record.median-np.median(difference))<1e-12
    gain=-difference if record.metric=="best10_regret" else difference
    assert record.wins==int((gain>1e-12).sum()) and record.ties==int((abs(gain)<=1e-12).sum()) and record.losses==int((gain< -1e-12).sum())
original=pd.concat([pd.read_csv(ROOT/f"evidence/tabicl_round10_20261025/runs/tabicl_round10_20261025_development_{phase}/metrics.csv",float_precision="round_trip") for phase in ("random","motif")])
for phase in ("random","motif"):
    pivot=original[original.phase==phase].pivot(index="seed",columns="recipe_id",values="total_seconds").sort_index()
    expected=pivot.T_TABICL_P12/pivot.B_FUSION
    saved=cost[cost.phase==phase].sort_values("seed")
    assert np.allclose(expected.to_numpy(),saved.ratio,atol=1e-12)
ratio=float(cost[cost.phase=="random"].ratio.median())
gate=next(row for row in decision["gates"] if row["criterion"]=="median_paired_complete_cost_ratio")
assert abs(gate["observed"]-ratio)<1e-12 and gate["threshold"]==4
rules=plan["development_gate"];expected_gates={}
for control in ("B_FUSION","B_XGB"):
    def item(phase,metric):
        return paired[(paired.phase==phase)&(paired.baseline==control)&(paired.metric==metric)].iloc[0]
    expected_gates["random_spearman_gain_vs_"+control]=(item("random","spearman")["mean"],">=",rules["mean_spearman_gain_vs_both_controls_min"])
    expected_gates["adjusted_ci_lower_vs_"+control]=(item("random","spearman").ci_low,">",rules["both_adjusted_ci_lower_gt"])
    expected_gates["random_top10_delta_vs_"+control]=(item("random","top10_recall")["mean"],">=",rules["top10_delta_vs_both_controls_min"])
    expected_gates["random_regret_increase_vs_"+control]=(item("random","best10_regret")["mean"],"<=",rules["best10_regret_increase_vs_both_controls_max"])
fusion_pair=paired[(paired.phase=="random")&(paired.baseline=="B_FUSION")&(paired.metric=="spearman")].iloc[0]
expected_gates["wins_vs_fusion"]=(fusion_pair.wins/30,">=",rules["wins_vs_fusion_fraction_min"])
for endpoint,key,operation in (("spearman","motif_spearman_delta_vs_fusion_min",">="),("top10_recall","motif_top10_delta_vs_fusion_min",">="),("best10_regret","motif_regret_increase_vs_fusion_max","<=")):
    row=paired[(paired.phase=="motif")&(paired.baseline=="B_FUSION")&(paired.metric==endpoint)].iloc[0]
    expected_gates["motif_"+endpoint+"_vs_fusion"]=(row["mean"],operation,rules[key])
expected_gates["median_paired_complete_cost_ratio"]=(ratio,"<=",rules["median_per_seed_complete_cost_ratio_vs_fusion_max"])
warm=original[(original.phase=="random")&(original.recipe_id=="T_TABICL_P12")].warm_401_seconds.median()
expected_gates["median_warm_401_seconds"]=(warm,"<=",rules["median_warm_context_new401_seconds_max"])
assert len(expected_gates)==len(decision["gates"])
for gate in decision["gates"]:
    observed,operation,threshold=expected_gates[gate["criterion"]]
    assert abs(gate["observed"]-observed)<1e-12 and gate["operation"]==operation and gate["threshold"]==threshold
    if gate["operation"]==">=":passed=gate["observed"]>=gate["threshold"]
    elif gate["operation"]=="<=":passed=gate["observed"]<=gate["threshold"]
    else:passed=gate["observed"]>gate["threshold"]
    assert passed==gate["pass"]
candidate=frame[(frame.phase=="random")&(frame.recipe_id=="T_TABICL_P12")].spearman
assert len(candidate)==30 and abs(candidate.mean()-decision["candidate_random_mean_spearman"])<1e-12
assert all(gate["pass"] for gate in decision["gates"])==decision["development_gates_pass"]
qualified=decision["development_gates_pass"] and candidate.mean()>=.60
assert qualified==decision["confirmation_eligible"]
assert not decision["confirmation_started"] and not decision["algorithm_stage_authorized"]
assert not list((ROOT/"evidence/tabicl_round10_20261025/runs").glob("*confirmation*"))
result={"status":"PASS","adjusted_primary_comparisons":2,"paired_records":len(paired),"cost_seed_pairs":60,
    "confidence_level":.975,"resamples":20000,"median_of_seed_ratios":ratio,
    "complete_flow_qualification_verified":True,"confirmation_started":False}
(REPORT/"summary_audit.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
(REPORT/"COMPLETE.json").write_text(json.dumps({"status":decision["status"],
    "report":"docs/汇报/第十轮TabICLv2回归实验报告_20261025.md","independent_audit":"PASS",
    "summary_audit":"PASS","formal_outputs":300,"confirmation_started":False,"scheduled_monitoring_created":False},ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
print(json.dumps(result))
