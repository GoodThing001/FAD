"""Fixed TabPFN flows, complete costs and development-only budgets."""
from __future__ import annotations
import json
from pathlib import Path
import time
import numpy as np
from scipy.stats import rankdata
from scripts.reproduction.rnafm_round9_20261025.common import metrics,outer_split,save_csv,save_json
from scripts.reproduction.tabicl_round10_20261025.common import p12

ROOT=Path(__file__).resolve().parents[3]
ID="tabpfn_round12_20261025"
REPORT=ROOT/"reports"/ID/"execution"
PLAN_PATH=ROOT/"configs/experiments"/ID/"frozen_plan.json"
MEMBERS=("T_PFN_P12","T_PFN_C12","T_TABICL","B_XGB","B_CAT","B_RF")
FUSIONS={"B_FUSION":MEMBERS[3:]}
ARMS=MEMBERS+tuple(FUSIONS)


def plan():return json.loads(PLAN_PATH.read_text(encoding="utf-8"))


def fusion(frames,arm):
    names=FUSIONS[arm];reference=frames[names[0]]
    keys=["canonical_index","candidate_id"]
    if reference[keys].duplicated().any():raise ValueError("duplicate_candidate_key")
    index=reference[keys].set_index(keys).index
    ranked=[]
    for name in names:
        current=frames[name]
        if current[keys].duplicated().any():raise ValueError("duplicate_candidate_key")
        current=current.set_index(keys)
        if len(current)!=len(index) or set(current.index)!=set(index):raise ValueError("member_query_set_mismatch")
        values=current.loc[index,"prediction"].to_numpy(float)
        if not np.isfinite(values).all():raise ValueError("nonfinite_member_prediction")
        ranked.append(rankdata(values,method="average")/len(index))
    return np.mean(ranked,axis=0)


def logical_cost(arm,features,member_seconds,rank_seconds=0.0):
    names=FUSIONS.get(arm,(arm,))
    feature=features["P12"] if any(name in names for name in ("T_PFN_P12","T_TABICL","B_XGB")) else 0.0
    if "T_PFN_C12" in names:feature+=features["C12"]
    if any(name in names for name in ("B_CAT","B_RF")):feature+=features["sequence"]
    feature+=sum(features.get("assembly_"+name,0.0) for name in names)
    return {"feature_seconds":float(feature),"member_seconds":float(sum(member_seconds[name] for name in names)),
        "rank_seconds":float(rank_seconds),"total_seconds":float(feature+sum(member_seconds[name] for name in names)+rank_seconds)}


def paired(values,level=.975):
    delta=np.asarray(values,float)
    if delta.shape!=(30,) or not np.isfinite(delta).all():raise ValueError("complete_thirty_pairs_required")
    rng=np.random.default_rng(2026102512)
    means=delta[rng.integers(0,30,(20000,30))].mean(1)
    interval=np.quantile(means,[(1-level)/2,(1+level)/2])
    return {"mean":float(delta.mean()),"median":float(np.median(delta)),"ci_low":float(interval[0]),"ci_high":float(interval[1]),
        "confidence_level":level,"wins":int((delta>1e-12).sum()),"ties":int((abs(delta)<=1e-12).sum()),"losses":int((delta< -1e-12).sum())}


def gates(random,motif,cost_ratio,warm_seconds,complete,tabicl_ratio):
    rule=plan()["development_gate"];rows=[]
    def add(name,value,operation,threshold):
        passed=value>=threshold if operation==">=" else value>threshold if operation==">" else value<=threshold
        rows.append({"criterion":name,"observed":float(value),"operation":operation,"threshold":threshold,"pass":bool(passed)})
    add("complete_and_audited",int(complete),">=",1)
    add("random_spearman_gain",random["spearman"]["mean"],">=",rule["random_mean_paired_spearman_gain_vs_TabICL_min"])
    add("adjusted_ci_lower",random["spearman"]["ci_low"],">",rule["random_adjusted_97_5_ci_lower_gt"])
    add("random_spearman_win_fraction",random["spearman"]["wins"]/30,">=",rule["random_win_fraction_vs_TabICL_min"])
    add("random_top10_delta",random["top10_recall"]["mean"],">=",rule["random_mean_top10_recall_delta_vs_TabICL_min"])
    add("random_regret_increase",random["best10_regret"]["mean"],"<=",rule["random_mean_best10_regret_increase_vs_TabICL_max"])
    for endpoint,key,op in (("spearman","motif_mean_spearman_delta_vs_TabICL_min",">="),("top10_recall","motif_mean_top10_recall_delta_vs_TabICL_min",">="),("best10_regret","motif_mean_best10_regret_increase_vs_TabICL_max","<=")):
        add("motif_"+endpoint,motif[endpoint]["mean"],op,rule[key])
    add("median_complete_cost_ratio",cost_ratio,"<=",rule["median_random_seedwise_complete_cost_ratio_vs_original_fusion_max"])
    add("median_full_warm401_seconds",warm_seconds,"<=",rule["median_random_end_to_end_warm401_seconds_max"])
    add("median_complete_ratio_vs_TabICL",tabicl_ratio,"<=",rule["median_random_seedwise_complete_cost_ratio_vs_TabICL_max"])
    return rows


def eligible(gate_rows,mean_spearman):
    return all(row["pass"] for row in gate_rows) and mean_spearman>=plan()["development_gate"]["qualification_additional_random_mean_spearman_min"]


class Budget:
    def __init__(self):
        REPORT.mkdir(parents=True,exist_ok=True);clock=REPORT/"stage_clock.json"
        if not clock.exists():save_json(clock,{"development_started_unix":time.time()})
        self.started=json.loads(clock.read_text())["development_started_unix"]

    def check(self):
        limits=plan()["budget"]
        ledgers=[json.loads(path.read_text()) for run in (ROOT/"runs").glob(ID+"_*") if run.is_dir()
                 for path in (run/"checkpoints").glob("*_resource*.json")]
        totals={key:sum(row.get(key,0) for row in ledgers) for key in
            ("cpu_seconds","gpu_elapsed_seconds","context_fits","tree_fits","predict_calls","logical_views","tree_predict_calls","tabpfn_context_fits","tabpfn_predict_calls","tabpfn_logical_views","tabpfn_context_views")}
        totals["wall_seconds"]=time.time()-self.started
        totals["artifact_bytes"]=sum(path.stat().st_size for run in (ROOT/"runs").glob(ID+"_*") if run.is_dir() for path in run.rglob("*") if path.is_file())
        if totals["cpu_seconds"]>limits["development_cpu_core_hours_max"]*3600 or totals["gpu_elapsed_seconds"]>limits["development_gpu_cuda_event_seconds_max"] or totals["wall_seconds"]>limits["development_wall_hours_max"]*3600:
            raise RuntimeError("frozen_execution_time_budget")
        if totals["predict_calls"]>96 or totals["logical_views"]>768 or totals["context_fits"]>66 or totals["tree_fits"]>180 or totals["tree_predict_calls"]>450 or totals["tabpfn_context_fits"]>132 or totals["tabpfn_predict_calls"]>192 or totals["tabpfn_logical_views"]>1536 or totals["tabpfn_context_views"]>1056:
            raise RuntimeError("frozen_model_call_budget")
        if totals["artifact_bytes"]>limits["new_artifacts_gib_max"]*2**30:raise RuntimeError("artifact_budget")
        if any(row.get("peak_rss_gib",0)>16 or row.get("peak_allocated_gib",0)>24 or row.get("peak_reserved_gib",0)>24 for row in ledgers):raise RuntimeError("frozen_memory_budget")
        return totals
