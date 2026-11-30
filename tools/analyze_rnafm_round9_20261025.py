"""Apply frozen conditional-gain and cost gates to audited ninth-round results."""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr,rankdata

ROOT=Path(__file__).resolve().parents[1]
REPORT=ROOT/"reports/rnafm_round9_20261025"
RUNS=ROOT/"evidence/rnafm_round9_20261025/runs"
PLAN=json.loads((ROOT/"configs/experiments/rnafm_round9_20261025/frozen_plan.json").read_text(encoding="utf-8"))
ELIGIBLE=["P12_PT_ORDERED","P12_PT_POOL"]
DEV={"random":"rnafm_round9_20261025_development_random","motif":"rnafm_round9_20261025_development_motif"}


def dump(name,obj):
    (REPORT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")


def bootstrap(delta,level):
    rng=np.random.default_rng(20261025)
    means=np.mean(delta[rng.integers(0,len(delta),size=(20000,len(delta)))],axis=1)
    return [float(np.quantile(means,(1-level)/2)),float(np.quantile(means,(1+level)/2))]


def paired(frame,arm,control,metric,level):
    pivot=frame.pivot(index="seed",columns="recipe_id",values=metric)
    delta=(pivot[arm]-pivot[control]).to_numpy(dtype=float)
    beneficial=-delta if metric in ("best10_regret","mae","rmse") else delta
    return {"mean_delta":float(delta.mean()),"median_delta":float(np.median(delta)),
            "interval_level":level,"ci":bootstrap(delta,level),"wins":int(np.sum(beneficial>1e-12)),
            "ties":int(np.sum(abs(beneficial)<=1e-12)),"losses":int(np.sum(beneficial< -1e-12)),
            "positive_delta_better":metric not in ("best10_regret","mae","rmse")}


def accepted(name):
    audit=json.loads((REPORT/(name+"_audit.json")).read_text(encoding="utf-8"))
    if audit["status"]!="PASS":
        raise ValueError("incomplete_audit: "+name)
    manifest=json.loads((RUNS/name/"run_manifest.json").read_text(encoding="utf-8"))
    entry=json.loads((RUNS/name/"config.json").read_text(encoding="utf-8"))["entrypoint"]
    namespace="scripts/reproduction/rnafm_round9_20261025/"
    used=[entry,namespace+"common.py",namespace+"__init__.py","scripts/run_experiment.py"]
    used+=(["scripts/reproduction/refresh_benchmark_20261021.py","scripts/reproduction/refresh_features_20261021.py"]
        if entry.endswith("benchmark.py") else [namespace+"encoder.py"])
    for relative in used:
        expected=manifest["source_manifest"]["files"][relative]
        if hashlib.sha256((ROOT/relative).read_bytes()).hexdigest()!=expected:
            raise ValueError("runtime_source_record_mismatch: "+relative)
    return pd.read_csv(RUNS/name/"metrics.csv",float_precision="round_trip")


def costs(frame,phase,timing,extraction,split_count):
    records=[]
    arms=[a for a in frame.recipe_id.unique() if not a.startswith("B_")]
    pivot=frame.pivot(index="seed",columns="recipe_id",values="total_seconds")
    p12=frame[frame.recipe_id=="H_P12"].set_index("seed")
    # P12 construction is shared with the three fixed members exactly once.
    fusion=pivot.B_FUSION+p12.feature_construction_seconds
    for arm in arms:
        rows=frame[frame.recipe_id==arm].set_index("seed")
        kind="pretrained" if "PT_" in arm else "random" if "RND_" in arm else None
        allocation=0.0 if kind is None else float(extraction[extraction.encoder==kind].total_seconds.iloc[0])/split_count
        for seed,row in rows.iterrows():
            records.append({"seed":seed,"phase":phase,"recipe_id":arm,
                "inner_transform_seconds":row.inner_transform_seconds,"inner_head_seconds":row.inner_head_seconds,
                "inner_search_seconds":row.inner_search_seconds,"final_transform_seconds":row.final_transform_seconds,
                "final_fit_seconds":row.final_fit_seconds,"cached_prediction_seconds":row.prediction_seconds,
                "feature_construction_seconds":row.feature_construction_seconds,
                "total_cached_seconds":row.total_cached_seconds,"one_time_extraction_allocation_seconds":allocation,
                "total_amortized_seconds":row.total_cached_seconds+allocation,
                "fusion_total_complete_seconds":fusion.loc[seed],
                "seedwise_cost_ratio":(row.total_cached_seconds+allocation)/fusion.loc[seed]})
    return pd.DataFrame(records)


def strata(run_id):
    run=RUNS/run_id
    config=json.loads((run/"config.json").read_text(encoding="utf-8"))["arguments"]
    table=pd.read_csv(run/"metrics.csv")
    records=[]
    for row in table.itertuples():
        pred=pd.read_csv(run/"checkpoints/cells"/row.prediction_file,float_precision="round_trip")
        if row.recipe_id=="B_FUSION":
            members=[pd.read_csv(run/"checkpoints/cells"/f"{row.phase}_{row.seed}_{arm}.csv",float_precision="round_trip").prediction.to_numpy() for arm in ("B_XGB","B_CAT","B_RF")]
            pred["prediction"]=sum(rankdata(p)/len(p) for p in members)/3
        for name,mask in (("1",pred.min_train_hamming==1),("2",pred.min_train_hamming==2),(">=3",pred.min_train_hamming>=3)):
            part=pred[mask]
            if len(part)<20:
                continue
            y,p=part.truth.to_numpy(),part.prediction.to_numpy()
            ix=part.canonical_index.to_numpy()
            a=np.lexsort((ix,np.round(y,12)));b=np.lexsort((ix,np.round(p,12)));k=int(np.ceil(len(y)/10))
            records.append({"seed":row.seed,"phase":row.phase,"recipe_id":row.recipe_id,"distance":name,"n":len(part),
                "spearman":0.0 if np.ptp(p)==0 or np.ptp(y)==0 else float(pearsonr(rankdata(y),rankdata(p))[0]),
                "top10_recall":len(set(a[:k])&set(b[:k]))/k,
                "best10_regret":float(y[b[:10]].min()-y.min())})
    return records


def execution_cost(tables,run_names):
    physical=[]
    stages=[]
    baselines=[]
    for phase,table in tables.items():
        run=RUNS/run_names[phase]
        for path in sorted((run/"checkpoints").glob("seed_*_complete.json")):
            row=json.loads(path.read_text(encoding="utf-8"))
            physical.append({"phase":phase,**row})
        p12=table[table.recipe_id=="H_P12"].set_index("seed")
        for row in table[table.recipe_id.str.startswith("B_")].to_dict(orient="records"):
            construction=float(p12.loc[row["seed"],"feature_construction_seconds"])
            if row["recipe_id"]=="B_FUSION":
                construction+=row["feature_seconds"]
                preparation=0.0
                fit=row["member_seconds"]
                inference=row["rank_seconds"]
                complete=row["total_seconds"]+float(p12.loc[row["seed"],"feature_construction_seconds"])
            else:
                if row["recipe_id"]!="B_XGB":
                    construction=float(table[(table.seed==row["seed"])&(table.recipe_id=="B_FUSION")].feature_seconds.iloc[0])
                preparation=row["preparation_seconds"]
                fit=row["fit_seconds"]
                inference=row["prediction_seconds"]
                complete=construction+row["total_seconds"]
            baselines.append({"phase":phase,"seed":row["seed"],"recipe_id":row["recipe_id"],
                "feature_construction_seconds":construction,"preparation_seconds":preparation,
                "fit_or_member_seconds":fit,"prediction_or_rank_seconds":inference,"complete_seconds":complete})
    for name in ("rnafm_round9_20261025_cache",*run_names.values(),"rnafm_round9_20261025_timing_development"):
        run=RUNS/name
        manifest=json.loads((run/"run_manifest.json").read_text(encoding="utf-8"))
        done=json.loads((run/"DONE").read_text(encoding="utf-8"))
        begin=datetime.fromisoformat(manifest["created_at"])
        end=datetime.fromisoformat(done["completed_at"])
        stages.append({"run_id":name,"started_at_server":begin.isoformat(),"completed_at_server":end.isoformat(),
            "wall_seconds":(end-begin).total_seconds(),"metrics_rows":done["metrics_rows"]})
    pd.DataFrame(physical).to_csv(REPORT/"physical_execution_per_seed.csv",index=False)
    pd.DataFrame(stages).to_csv(REPORT/"run_wall_cost.csv",index=False)
    base=pd.DataFrame(baselines)
    base.to_csv(REPORT/"baseline_cost_per_seed.csv",index=False)
    base.groupby(["phase","recipe_id"]).median(numeric_only=True).reset_index().to_csv(REPORT/"baseline_cost_summary.csv",index=False)
    counts={key:sum(row[key] for row in physical) for key in ("inner_ridge_fits","final_ridge_fits","fixed_member_fits","pca_fits")}
    budgets={"inner_ridge_fits":PLAN["budget"]["development_inner_ridge_fits_max"],
        "final_ridge_fits":PLAN["budget"]["development_final_ridge_fits_max"],
        "fixed_member_fits":PLAN["budget"]["development_fixed_member_fits_max"],
        "pca_fits":PLAN["budget"]["development_pca_fits_max"]}
    if len(physical)!=60 or counts!=budgets or any(row["failed_rows"] for row in physical):
        raise ValueError("development_execution_budget_or_completion")
    intervals=sorted((datetime.fromisoformat(s["started_at_server"]),datetime.fromisoformat(s["completed_at_server"])) for s in stages)
    merged=[]
    for begin,end in intervals:
        if merged and begin<=merged[-1][1]:
            merged[-1]=(merged[-1][0],max(end,merged[-1][1]))
        else:
            merged.append((begin,end))
    report={"status":"COMPLETE","runtime_source_records_match":True,"training_workers":6,"threads_per_training_worker":1,
        "actual_fit_counts":counts,"frozen_fit_budgets":budgets,"failed_outer_cells":0,
        "maximum_worker_peak_rss_gib":max(row["peak_rss_gib"] for row in physical),
        "summed_seed_worker_wall_seconds":sum(row["physical_wall_seconds"] for row in physical),
        "summed_shared_inner_transform_seconds":sum(row["physical_inner_transform_seconds"] for row in physical),
        "summed_shared_final_transform_seconds":sum(row["physical_final_transform_seconds"] for row in physical),
        "head_bundle_serialization_seconds":sum(row["artifact_write_seconds"] for row in physical),
        "union_formal_run_wall_seconds":sum((end-begin).total_seconds() for begin,end in merged),
        "elapsed_first_start_to_last_finish_seconds":(max(end for _,end in intervals)-intervals[0][0]).total_seconds(),
        "run_wall_cost":stages,
        "wall_time_definition":"runner creation to DONE, including interpreter/startup, scheduling, checkpoint and metrics I/O; overlapping runs counted once in union; audit and transfer separate"}
    dump("execution_cost.json",report)
    return report


def development():
    extraction=accepted("rnafm_round9_20261025_cache")
    timing=accepted("rnafm_round9_20261025_timing_development")
    tables={phase:accepted(name) for phase,name in DEV.items()}
    actual_cost=execution_cost(tables,DEV)
    selection=[]
    coverage=[]
    for phase,name in DEV.items():
        run=RUNS/name
        for row in tables[phase].itertuples():
            if row.recipe_id.startswith("B_"):
                continue
            selection.append({"phase":phase,"seed":row.seed,"recipe_id":row.recipe_id,"chosen_lambda":row.chosen_lambda})
        for row in tables[phase][tables[phase].recipe_id=="H_P12"].itertuples():
            pred=pd.read_csv(run/"checkpoints/cells"/row.prediction_file)
            for label,mask in (("1",pred.min_train_hamming==1),("2",pred.min_train_hamming==2),(">=3",pred.min_train_hamming>=3)):
                n=int(mask.sum())
                coverage.append({"phase":phase,"seed":row.seed,"distance":label,"n_test":n,"reported":n>=20})
    pd.DataFrame(selection).groupby(["phase","recipe_id","chosen_lambda"]).size().rename("seed_count").reset_index().to_csv(REPORT/"selected_lambda_counts.csv",index=False)
    pd.DataFrame(coverage).to_csv(REPORT/"distance_coverage.csv",index=False)
    pair_rows=[]
    phase_results={}
    all_cost=[]
    for phase,table in tables.items():
        c=costs(table,phase,timing,extraction,60)
        all_cost.append(c)
        phase_results[phase]={}
        for arm in ELIGIBLE:
            matched=arm.replace("_PT_","_RND_")
            item={}
            for control in ("H_P12",matched,"B_FUSION","B_XGB"):
                item[control]={}
                for metric in ("spearman","top10_recall","best10_regret"):
                    primary=phase=="random" and metric=="spearman" and control!="B_XGB"
                    result=paired(table,arm,control,metric,1-.05/6 if primary else .95)
                    item[control][metric]=result
                    pair_rows.append({"phase":phase,"recipe_id":arm,"control":control,"metric":metric,
                        "primary":primary,**{k:v for k,v in result.items() if k!="ci"},
                        "ci_lower":result["ci"][0],"ci_upper":result["ci"][1]})
            arm_cost=c[c.recipe_id==arm]
            timed=timing[timing.recipe_id==arm]
            item["median_seedwise_cost_ratio"]=float(arm_cost.seedwise_cost_ratio.median())
            item["median_warm_401_seconds"]=float(timed.warm_401_seconds.median())
            phase_results[phase][arm]=item
        for arm in [entry["id"] for entry in PLAN["controlled_arms"] if entry["id"] not in ELIGIBLE]:
            controls=["H_P12","B_XGB","B_FUSION"]
            if arm in ("PT_ORDERED","PT_POOL"):
                controls.append(arm.replace("PT_","RND_"))
            for control in controls:
                if control==arm:
                    continue
                for metric in ("spearman","top10_recall","best10_regret"):
                    result=paired(table,arm,control,metric,.95)
                    pair_rows.append({"phase":phase,"recipe_id":arm,"control":control,"metric":metric,"primary":False,
                        **{k:v for k,v in result.items() if k!="ci"},"ci_lower":result["ci"][0],"ci_upper":result["ci"][1]})
    gate=PLAN["development_promotion_gate"]
    decisions={}
    for arm in ELIGIBLE:
        random,motif=phase_results["random"][arm],phase_results["motif"][arm]
        controls=("H_P12",arm.replace("_PT_","_RND_"),"B_FUSION")
        checks={"three_random_mean_gains":all(random[c]["spearman"]["mean_delta"]>=.005 for c in controls),
                "three_adjusted_intervals":all(random[c]["spearman"]["ci"][0]>0 for c in controls),
                "wins_vs_fusion":random["B_FUSION"]["spearman"]["wins"]/30>=.60,
                "nondegradation_vs_XGB":random["B_XGB"]["spearman"]["mean_delta"]>=0,
                "random_top10":all(random[c]["top10_recall"]["mean_delta"]>=-.01 for c in ("H_P12","B_FUSION")),
                "random_regret":all(random[c]["best10_regret"]["mean_delta"]<=.5 for c in ("H_P12","B_FUSION")),
                "motif_spearman":motif["B_FUSION"]["spearman"]["mean_delta"]>=-.01,
                "motif_top10":motif["B_FUSION"]["top10_recall"]["mean_delta"]>=-.02,
                "motif_regret":motif["B_FUSION"]["best10_regret"]["mean_delta"]<=1,
                "cost_ratio":random["median_seedwise_cost_ratio"]<=4,
                "uncached_inference":random["median_warm_401_seconds"]<=10}
        decisions[arm]={"checks":checks,"pass":all(checks.values())}
    passing=[arm for arm in ELIGIBLE if decisions[arm]["pass"]]
    winner=None
    for arm in passing:
        if winner is None:
            winner=arm
            continue
        a,b=phase_results["random"][arm],phase_results["random"][winner]
        delta=a["B_FUSION"]["spearman"]["mean_delta"]-b["B_FUSION"]["spearman"]["mean_delta"]
        if delta>1e-12 or (abs(delta)<=1e-12 and a["median_seedwise_cost_ratio"]<b["median_seedwise_cost_ratio"]):
            winner=arm
    pd.DataFrame(pair_rows).to_csv(REPORT/"development_paired.csv",index=False)
    per_seed=[]
    pivots={}
    for row in pair_rows:
        key=(row["phase"],row["metric"])
        if key not in pivots:
            pivots[key]=tables[key[0]].pivot(index="seed",columns="recipe_id",values=key[1])
        pivot=pivots[key]
        for seed in pivot.index:
            candidate=float(pivot.loc[seed,row["recipe_id"]])
            control=float(pivot.loc[seed,row["control"]])
            per_seed.append({"phase":key[0],"seed":seed,"recipe_id":row["recipe_id"],"control":row["control"],
                "metric":key[1],"primary":row["primary"],"candidate_value":candidate,"control_value":control,
                "delta":candidate-control,"positive_delta_better":row["positive_delta_better"]})
    pd.DataFrame(per_seed).to_csv(REPORT/"paired_per_seed.csv",index=False)
    combined=pd.concat(all_cost,ignore_index=True)
    combined.to_csv(REPORT/"cost_per_seed.csv",index=False)
    combined.groupby(["phase","recipe_id"]).median(numeric_only=True).reset_index().to_csv(REPORT/"cost_summary.csv",index=False)
    pd.concat(tables.values()).groupby(["phase","recipe_id"])[["spearman","top10_recall","best10_regret","mae","rmse"]].mean().reset_index().to_csv(REPORT/"development_mean_metrics.csv",index=False)
    distance=pd.DataFrame([row for name in DEV.values() for row in strata(name)])
    distance.to_csv(REPORT/"distance_per_seed.csv",index=False)
    distance.groupby(["phase","recipe_id","distance"])[["spearman","top10_recall","best10_regret","n"]].mean().reset_index().to_csv(REPORT/"distance_summary.csv",index=False)
    end_to_end=[]
    for arm,rows in timing.groupby("recipe_id"):
        item={"recipe_id":arm,"timing_seeds":len(rows),"representation_cache_used":False}
        for field in ("single_seconds","warm_401_seconds","cold_encoder_load_seconds","head_bundle_load_seconds","cold_model_total_seconds"):
            item[field+"_median"]=float(rows[field].median())
            item[field+"_p95"]=float(rows[field].quantile(.95))
        end_to_end.append(item)
    pd.DataFrame(end_to_end).to_csv(REPORT/"end_to_end_cost_summary.csv",index=False)
    dump("full_cost.json",{"hardware":"RTX 5090 GPU0; six single-thread Linux CPU workers",
        "one_time_encoder_cost":extraction.to_dict(orient="records"),
        "download":"existing pinned public asset reused; no new weight download in formal development",
        "logical_arm_cost_medians":combined.groupby(["phase","recipe_id"]).median(numeric_only=True).reset_index().to_dict(orient="records"),
        "baseline_cost_medians":pd.read_csv(REPORT/"baseline_cost_summary.csv").to_dict(orient="records"),
        "uncached_end_to_end":end_to_end,"encoder_cold_setup_measurements":1,
        "cold_setup_definition":"one measured encoder cold setup shared across timing rows; per-fold head bundles loaded separately",
        "physical_execution":actual_cost,
        "gate_cost_definition":PLAN["cost"]["training_cost_gate"],
        "per_seed_cost_table":"cost_per_seed.csv","baseline_per_seed_table":"baseline_cost_per_seed.csv",
        "physical_per_seed_table":"physical_execution_per_seed.csv"})
    dump("audit_summary.json",{"status":"PASS","runs":[json.loads((REPORT/(name+"_audit.json")).read_text(encoding="utf-8"))
        for name in ("rnafm_round9_20261025_cache",*DEV.values(),"rnafm_round9_20261025_timing_development")],
        "implementation_checks":json.loads((REPORT/"implementation_checks.json").read_text(encoding="utf-8")),
        "source_records_match":True,"all_required_arms_complete":True})
    output={"status":"DEVELOPMENT_AUDITED","phase_results":phase_results,"decisions":decisions,
            "promoted_workflow":winner,"algorithm_stage_authorized":False,"next_stage":"surrogate_model",
            "confirmation_mean_test_spearman":None,"threshold_0_60_met":None,
            "one_time_encoder_cost":extraction.to_dict(orient="records"),"execution_cost":actual_cost,
            "scope_decision":"one conditional 100-seed confirmation only if promoted_workflow is nonnull; algorithm phase closed"}
    dump("development_decision.json",output)
    dump("stage_decision.json",{"round":9,"dataset_id":PLAN["dataset"]["id"],
        "status":"COMPLETE_NO_PROMOTION" if winner is None else "AWAITING_FROZEN_CONFIRMATION",
        "development_random_seeds":30,"development_motif_seeds":30,"outer_prediction_cells":780,
        "independent_audit":"PASS","promoted_workflow":winner,
        "confirmation_status":"NOT_TRIGGERED" if winner is None else "PENDING",
        "confirmation_seed_count":0,"confirmation_mean_test_spearman":None,"threshold_0_60_met":None,
        "retained_mainline":["fixed_XGB_P12_raw_squared_error","original_three_member_equal_rank_fusion"],
        "next_stage":"surrogate_model","algorithm_stage_authorized":False,
        "frozen_candidates_splits_budgets_and_gates_unchanged":True})
    print(json.dumps({"promoted_workflow":winner,"decisions":decisions}))


def confirmation():
    decision=json.loads((REPORT/"development_decision.json").read_text(encoding="utf-8"))
    arm=decision["promoted_workflow"]
    if arm is None:
        raise ValueError("no_development_promotion")
    table=accepted("rnafm_round9_20261025_confirmation_random")
    timing=accepted("rnafm_round9_20261025_timing_confirmation")
    extraction=accepted("rnafm_round9_20261025_cache")
    cost=costs(table,"confirmation",timing,extraction,100)
    result={control:{metric:paired(table,arm,control,metric,1-.05/3 if metric=="spearman" and control!="B_XGB" else .95)
            for metric in ("spearman","top10_recall","best10_regret")} for control in ("H_P12",arm.replace("_PT_","_RND_"),"B_FUSION","B_XGB")}
    controls=("H_P12",arm.replace("_PT_","_RND_"),"B_FUSION")
    checks={"three_mean_gains":all(result[c]["spearman"]["mean_delta"]>=.005 for c in controls),
            "three_adjusted_intervals":all(result[c]["spearman"]["ci"][0]>0 for c in controls),
            "wins":result["B_FUSION"]["spearman"]["wins"]>=60,
            "vs_xgb":result["B_XGB"]["spearman"]["mean_delta"]>=0,
            "top10":all(result[c]["top10_recall"]["mean_delta"]>=-.01 for c in ("H_P12","B_FUSION")),
            "regret":all(result[c]["best10_regret"]["mean_delta"]<=.5 for c in ("H_P12","B_FUSION")),
            "cost":float(cost[cost.recipe_id==arm].seedwise_cost_ratio.median())<=4,
            "inference":float(timing.warm_401_seconds.median())<=10}
    mean=float(table[table.recipe_id==arm].spearman.mean())
    cost.to_csv(REPORT/"confirmation_cost_per_seed.csv",index=False)
    dump("confirmation_decision.json",{"workflow":arm,"paired":result,"checks":checks,"adopt":all(checks.values()),
        "confirmation_mean_test_spearman":mean,"threshold_0_60_met":mean>=.60,
        "algorithm_stage_authorized":False,"next_stage":"surrogate_model"})
    dump("stage_decision.json",{"round":9,"dataset_id":PLAN["dataset"]["id"],"status":"COMPLETE_CONFIRMATION_AUDITED",
        "development_random_seeds":30,"development_motif_seeds":30,"outer_prediction_cells":1480,
        "independent_audit":"PASS","promoted_workflow":arm,"confirmation_status":"COMPLETE",
        "confirmation_seed_count":100,"confirmation_mean_test_spearman":mean,"threshold_0_60_met":mean>=.60,
        "adopt_pretrained_workflow":all(checks.values()),"next_stage":"surrogate_model","algorithm_stage_authorized":False,
        "frozen_candidates_splits_budgets_and_gates_unchanged":True})
    print(json.dumps({"adopt":all(checks.values()),"mean_spearman":mean,"algorithm_stage_authorized":False}))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--confirmation",action="store_true")
    args=parser.parse_args()
    confirmation() if args.confirmation else development()
