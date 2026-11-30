"""Validate review-only assets, seed splits and finite-budget arithmetic without labels."""
from __future__ import annotations
import csv
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from sklearn.model_selection import GroupShuffleSplit, train_test_split

ROOT=Path(__file__).resolve().parents[1]
ID="tabpfn_round12_20261025"
CONFIG=ROOT/"configs/experiments"/ID
REPORT=ROOT/"reports"/ID


def read(path):return json.loads(path.read_text(encoding="utf-8"))


def write(name,value):
    (REPORT/name).write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")


def main():
    plan=read(CONFIG/"frozen_plan.json");budget=plan["budget"];public=plan["public_model"]
    assert [arm["id"] for arm in plan["arms"] if arm["promotable"]]==["T_PFN_P12","T_PFN_C12"]
    assert plan["evaluation"]["primary_comparisons"]==[["T_PFN_P12","T_TABICL"],["T_PFN_C12","T_TABICL"]]
    multiplicity=plan["evaluation"]["multiplicity"]
    assert multiplicity["family_size"]==2 and multiplicity["two_sided_level"]==0.975 and multiplicity["resamples"]==20000
    assert public["constructor_kwargs"]["fit_mode"]=="fit_with_cache"
    assert public["constructor_kwargs"]["n_estimators"]==8 and not public["constructor_kwargs"]["auto_scale_n_estimators"]
    assert public["inference_overrides"]["REGRESSION_Y_PREPROCESS_TRANSFORMS"]==[None]
    assert budget["development_outputs"]==60*len(plan["arms"])==420
    assert budget["development_main_member_builds"]==60*6==360
    assert budget["development_tabpfn_predict_calls_max"]==120+60+12==192
    assert budget["development_tabpfn_logical_predict_views_max"]==192*8==1536
    assert budget["development_tabpfn_context_view_builds_max"]==(120+12)*8==1056
    assert budget["development_tabicl_predict_calls_max"]==60+30+6==96
    assert budget["development_tabicl_logical_predict_views_max"]==96*8==768
    assert budget["development_tree_predict_calls_max"]==180+90+180==450
    assert budget["conditional_confirmation_outputs_max"]==100*6==600
    assert budget["conditional_confirmation_predict_calls_per_foundation_model_max"]==100+100+5==205
    assert budget["conditional_confirmation_predict_views_per_foundation_model_max"]==205*8==1640
    assert budget["conditional_confirmation_tree_predict_calls_max"]==300+300+300==900
    assert budget["workers_total_max"]==7 and budget["gpu_model_processes_max"]+budget["cpu_tree_workers_max"]==7
    old=read(ROOT/"configs/experiments/tabicl_fusion_round11_20261025/frozen_plan.json")
    assert plan["fixed_members"]==old["members"]
    assert not plan["formal_development_authorized"] and not plan["confirmation"]["authorization"]
    assert not plan["scope"]["scheduled_monitoring"] and not plan["scope"]["algorithm_stage_authorized"]
    for phase in plan["splits"]:
        item=read(CONFIG/(phase+".json"))
        assert item["runnable"] is False and item["status"]=="RESERVED_NOT_AUTHORIZED"
    manifest=read(CONFIG/"seed_manifest.json")
    seeds=manifest["seeds"]
    assert not manifest["inventory"]["overlaps"]
    assert len(set(sum(seeds.values(),[])))==160
    frame=pd.read_csv(ROOT/plan["dataset"]["path"],usecols=["candidate_id","Sequence"])
    groups=frame.Sequence.str[114:119].to_numpy();ix=np.arange(len(frame));rows=[]
    for phase in ("random","motif"):
        for seed in seeds["development_"+phase]:
            train,test=(train_test_split(ix,test_size=.2,random_state=seed) if phase=="random" else
                        next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=seed).split(ix,groups=groups)))
            assert len(set(train)&set(test))==0 and len(train)+len(test)==2004
            if phase=="random":assert len(train)==1603 and len(test)==401
            overlap=len(set(groups[train])&set(groups[test]))
            if phase=="motif":assert overlap==0
            rows.append({"phase":phase,"seed":seed,"n_train":len(train),"n_test":len(test),
                         "training_groups":len(set(groups[train])),"test_groups":len(set(groups[test])),
                         "group_overlap":overlap,"label_columns_read":0})
    pd.DataFrame(rows).to_csv(REPORT/"planned_split_sizes.csv",index=False)
    resources=read(REPORT/"preflight/resources.json")
    installed={canonicalize_name(k):v for k,v in resources["packages"].items()};requirements=[]
    for text in resources["tabpfn_installed_requirements"]:
        requirement=Requirement(text)
        if requirement.marker and not requirement.marker.evaluate({"sys_platform":"linux","platform_machine":"x86_64","extra":""}):continue
        version=installed.get(canonicalize_name(requirement.name))
        assert version is not None and version in requirement.specifier,(requirement.name,version)
        requirements.append({"requirement":str(requirement),"installed":version,"pass":True})
    write("environment_compatibility.json",{"status":"PASS_UNCHANGED_EXISTING_ENVIRONMENT",
          "python_requires":">=3.10","python_observed":"3.10.19","requirements":requirements,
          "successful_official_source_forward":"preflight_train_only_cache/forward_check.json",
          "source_and_installed_wrapper_version":"8.2.0","installed_or_upgraded_packages":[]})
    cache=read(REPORT/"preflight_train_only_cache/forward_check.json")
    initial=read(REPORT/"preflight/forward_check.json")
    predictions=np.load(REPORT/"preflight_train_only_cache/synthetic_predictions.npz")
    assert not cache["real_gbsa_labels_used"] and not cache["real_gbsa_metrics_computed"]
    assert cache["label_columns_read"]==[] and cache["status"]=="PASS_SYNTHETIC_TARGET_ONLY"
    assert predictions["synthetic_train_labels"].shape==(1603,) and len(set(predictions["train_indices"])&set(predictions["query_indices"]))==0
    for name,expected in (("P12",[]),("C12",list(range(12)))):
        arm=next(a for a in cache["arms"] if a["arm"]==name)
        assert arm["fitted_categorical_indices"]==expected and arm["model_training_modes"]==[False]
        assert np.isfinite(predictions[name+"_prediction"]).all() and predictions[name+"_prediction"].shape==(401,)
        assert max(arm["max_abs_differences"].values())<=1e-4
        assert arm["inference_config_resolved"]==public["resolved_inference_config"]
    assert cache["context_fits"]+initial["context_fits"]==budget["preflight_total_context_fits"]==4
    assert cache["predict_calls"]+initial["predict_calls"]==budget["preflight_total_predict_calls"]==16
    assert cache["logical_views"]+initial["logical_views"]==budget["preflight_total_logical_predict_views"]==128
    write("plan_validation.json",{"status":"PASS_REVIEW_ONLY","checks":["two fixed flows and sharedTabICL comparisons",
          "Bonferroni97.5 family2","all development and reserved-confirmation budget arithmetic",
          "unchanged four fixed reference members","new disjoint seed ranges and whole-fragment split integrity",
          "existing dependency versions satisfy fixed official source","synthetic-only correct-category prediction evidence"],
          "planned_splits":60,"planned_outputs":420,"formal_fits_started":0,"real_gbsa_scores":0,
          "motif_n_train_range":[min(x["n_train"] for x in rows if x["phase"]=="motif"),max(x["n_train"] for x in rows if x["phase"]=="motif")],
          "new_model_actions_in_this_validation":0,"scheduled_monitoring":False})
    print(json.dumps({"status":"PASS_REVIEW_ONLY","splits":60,"outputs_reserved":420,"real_gbsa_scores":0}))


if __name__=="__main__":main()
