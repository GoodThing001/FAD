"""Write the reviewable eleventh-round protocol without running models."""
from __future__ import annotations

from copy import deepcopy
import csv
import json
from pathlib import Path

import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
ID="tabicl_fusion_round11_20261025"
CONFIG=ROOT/"configs/experiments"/ID
REPORT=ROOT/"reports"/ID
UPSTREAM=ROOT/"configs/experiments/tabicl_round10_20261025"
SEEDS={"development_random":list(range(121001,121031)),
       "development_motif":list(range(123001,123031)),
       "conditional_confirmation_random":list(range(122001,122101))}


def read(path):return json.loads(path.read_text(encoding="utf-8"))


def dump(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")


def inventory():
    proposed=set(sum(SEEDS.values(),[]));overlaps=[];files=[]
    def visit(value,path):
        if isinstance(value,dict):
            normalized={k.lower().replace("-","_"):v for k,v in value.items()}
            for key,item in normalized.items():
                if "seed" in key and "start" in key and isinstance(item,int):
                    count=normalized.get("seed_count",normalized.get("seeds",normalized.get("n_seeds",1)))
                    if isinstance(count,int):
                        match=proposed.intersection(range(item,item+count))
                        if match:overlaps.append({"file":path,"seeds":sorted(match)})
                if "seed" in key and isinstance(item,int) and item in proposed:
                    overlaps.append({"file":path,"seeds":[item]})
                visit(item,path)
        elif isinstance(value,list):
            if value and all(isinstance(x,int) for x in value):
                match=proposed.intersection(value)
                if match:overlaps.append({"file":path,"seeds":sorted(match)})
            else:
                for item in value:visit(item,path)
    sources=list((ROOT/"configs/experiments").rglob("*.json"))
    sources+=list((ROOT/"runs").rglob("config.json"))
    sources+=list((ROOT/"evidence").rglob("config.json"))
    for path in sorted(set(sources)):
        if CONFIG in path.parents:continue
        name=path.relative_to(ROOT).as_posix();files.append(name);visit(read(path),name)
    if overlaps:raise ValueError({"occupied_seeds":overlaps})
    return {"existing_config_files_examined":len(files),"files":files,"overlaps":overlaps,
        "scope":"experiment JSON seed starts/counts and explicit integer seed lists; saved local and recovered run configs"}


def main():
    if CONFIG.exists():raise FileExistsError("The frozen round11 directory already exists")
    old=read(UPSTREAM/"frozen_plan.json")
    previous=read(ROOT/"reports/tabicl_round10_20261025/execution/stage_decision.json")
    audited=read(ROOT/"reports/tabicl_round10_20261025/execution/independent_audit.json")
    summary_audit=read(ROOT/"reports/tabicl_round10_20261025/execution/summary_audit.json")
    if previous["status"]!="COMPLETE_NO_PROMOTION" or audited["status"]!="PASS" or summary_audit["status"]!="PASS":
        raise ValueError("Round10 audited completion required")
    active=read(ROOT/"data/active_dataset.json")
    with (ROOT/"data/registry.csv").open(encoding="utf-8-sig",newline="") as stream:
        registered=next(row for row in csv.DictReader(stream) if row["dataset_id"]==active["dataset_id"])
    if active["dataset_id"]!=old["dataset"]["id"] or active["path"]!=old["dataset"]["path"] or active["sha256"].lower()!=registered["sha256"].lower() or active["sha256"].lower()!=old["dataset"]["sha256"]:
        raise ValueError("Current registered dataset differs from the audited member dataset")
    frame=pd.read_csv(ROOT/active["path"],usecols=["candidate_id","Sequence"])
    if len(frame)!=2004 or not frame.Sequence.is_unique or not frame.Sequence.str.len().eq(149).all():raise ValueError("current_149nt_sequence_contract")
    seed_inventory=inventory()
    public=deepcopy(old["public_model"])
    if (ROOT/public["weight_path"]).stat().st_size!=public["weight_bytes"] or not (ROOT/public["source_path"]/"src/tabicl/_sklearn/regressor.py").exists():
        raise ValueError("Pinned public assets unavailable")
    original=read(ROOT/"evidence/refresh_20261021/reports/frozen_recipes.json")["recipes"][:3]
    if [(r["model"],r["features"]) for r in original]!=[("XGB","P"),("CatBoost","PE"),("RF","PKE")]:
        raise ValueError("Original fusion membership changed")
    members={"T_TABICL":{"features":"P12","model":"TabICLv2","public_model":public},
        "B_XGB":{"features":"P12","model":"XGB","parameters":deepcopy(old["mainline_controls"]["XGB"])},
        "B_CAT":{"features":"PE","model":"CatBoost","parameters":deepcopy(old["mainline_controls"]["CatBoost"])},
        "B_RF":{"features":"PKE","model":"RF","parameters":deepcopy(old["mainline_controls"]["RF"])}}
    arms=[{"id":"T_TABICL","kind":"energy_member","promotable":False},
        {"id":"B_XGB","kind":"energy_member","promotable":False},
        {"id":"B_CAT","kind":"energy_member","promotable":False},
        {"id":"B_RF","kind":"energy_member","promotable":False},
        {"id":"B_FUSION","kind":"rank_fusion_reference","members":["B_XGB","B_CAT","B_RF"],"weights":[1/3]*3,"promotable":False},
        {"id":"F_TX","kind":"rank_fusion_candidate","members":["T_TABICL","B_XGB"],"weights":[.5,.5],"promotable":True},
        {"id":"F_T3","kind":"rank_fusion_candidate","members":["T_TABICL","B_XGB","B_CAT","B_RF"],"weights":[.25]*4,"promotable":True}]
    splits={"development_random":{"seed_start":121001,"seed_count":30,"method":"train_test_split(test_size=0.2,random_state=outer_seed)","n_train":1603,"n_test":401},
        "development_motif":{"seed_start":123001,"seed_count":30,"method":"GroupShuffleSplit(n_splits=1,test_size=0.2,random_state=outer_seed)","groups":"Sequence[114:119]","n_test":"determined by whole groups"},
        "conditional_confirmation_random":{"seed_start":122001,"seed_count":100,"method":"same random 80/20 protocol"}}
    budget={"development_outer_splits":60,"development_physical_main_member_builds":240,
        "development_tabicl_context_fits":60,"development_tree_fits":180,"development_outputs":420,
        "development_main_tabicl_predict_calls":60,"development_warm_tabicl_predict_calls":30,
        "development_gpu_audit_replay_context_fits":6,"development_tabicl_predict_calls_total_max":96,
        "development_tabicl_logical_views_total_max":768,"development_main_tree_predict_calls":180,
        "development_warm_tree_predict_calls":90,"development_saved_tree_prediction_audit_calls":180,
        "development_tree_predict_calls_total_max":450,
        "confirmation_selected_workflows_max":1,"confirmation_outer_splits_max":100,
        "confirmation_outputs_max":600,"confirmation_tabicl_context_fits":100,"confirmation_tree_fits":300,
        "confirmation_main_tabicl_predict_calls":100,"confirmation_warm_tabicl_predict_calls":100,
        "confirmation_gpu_audit_replay_context_fits":5,"confirmation_tabicl_predict_calls_total_max":205,
        "confirmation_tabicl_logical_views_total_max":1640,"confirmation_main_tree_predict_calls":300,
        "confirmation_warm_tree_predict_calls":300,"confirmation_saved_tree_prediction_audit_calls":300,
        "confirmation_tree_predict_calls_total_max":900,
        "views_per_tabicl_predict":8,"regression_checkpoints":1,"weight_updates":0,"hpo_fits":0,"inner_selection_fits":0,
        "development_wall_hours_max":4,"development_cpu_core_hours_max":6,"development_gpu_cuda_event_seconds_max":1800,
        "confirmation_wall_hours_max":4,"confirmation_cpu_core_hours_max":10,"confirmation_gpu_cuda_event_seconds_max":3600,
        "workers_total_max":7,"gpu_model_processes_max":1,"cpu_tree_workers_max":6,"threads_per_worker":1,
        "peak_gpu_allocated_or_reserved_gib_max":24,"peak_process_rss_gib_max":16,"new_artifacts_gib_max":10,
        "sequence":"random then motif then six fixed audit replays; do not overlap stage workers",
        "runtime_failure":"preserve failed and pending units; stop rather than change views, context size, precision, features, member set or budgets"}
    gates={"applies_to_each_candidate":True,"all_60_splits_and_420_outputs_complete_and_audited":True,
        "random_mean_paired_spearman_gain_vs_TabICL_min":.005,"random_adjusted_ci_lower_gt":0.,
        "random_wins_vs_TabICL_fraction_min":.60,"random_mean_top10_recall_delta_vs_TabICL_min":-.01,
        "random_mean_best10_regret_increase_vs_TabICL_max":.5,
        "motif_mean_spearman_delta_vs_TabICL_min":-.01,"motif_mean_top10_recall_delta_vs_TabICL_min":-.02,
        "motif_mean_best10_regret_increase_vs_TabICL_max":1.,
        "median_random_complete_cost_ratio_vs_original_fusion_max":1.25,
        "median_random_full_pipeline_warm401_seconds_max":10.,
        "original_fusion_and_XGB":"paired secondary references; not extra primary endpoints or weight-selection targets"}
    cost={"logical_per_flow":"charge every member used by that flow its full preparation/fit/prediction cost once, plus label-free feature construction/assembly once per required block and rank fusion; do not divide by the number of arms sharing the physical fit",
        "P12_sharing":"TabICL and XGB share one deterministic P12 construction charge within a flow; fitted transformations are still member-specific and training-only",
        "tree_blocks":"original sequence_blocks construction/assembly included once per flow requiring PE/PKE; unchanged generator also constructs W, which is timed even though not an input",
        "complete_cost_components":["feature construction and assembly","member constructor and context/model preparation","all training-only preprocessing","full member fit including TabICL checkpoint read and GPU transfer","first complete outer-test prediction of every member","member rank normalization and fusion"],
        "cost_gate_denominator":"same-split complete original three-tree equal-rank fusion; 1.25 maximum median of30 seedwise ratios, not ratio of medians",
        "required_additional_ratios":["each candidate / same-split TabICL alone","each candidate / same-split fixed XGB","each candidate / original fusion"],
        "cost_tradeoff":"limit incremental cost relative to the existing full ensemble; the potentially much larger four-member cost relative to TabICL alone must remain explicit",
        "physical_budget":"one TabICL context and three tree fits per seed shared across all outputs; report physical CPU/GPU/wall/I-O separately from logical per-flow costs",
        "warm_timing":"for each random seed perform one additional complete401-query pipeline from raw149nt sequences; all four members transform/predict once, then time the two candidate and original fusions separately; derived timing can reuse these member outputs but must include all required member costs",
        "warm_boundary":"feature construction/assembly, query transforms, TabICL eight-view no-KV context recomputation, transfers, all member predictions, inverse scaling and rank aggregation; no refit and no reuse of a previous query prediction",
        "single_query":"rank fusion is relative to a candidate batch; do not treat single-query rank1 as an informative fused prediction or energy",
        "cold":"separate process imports, CUDA setup and asset validation; checkpoint load stays in every TabICL context-fit cost; record artifact I/O separately",
        "hardware":"TabICL on GPU0 and tree models on CPU; report both hardware and elapsed/core/GPU time; ratios are for this fixed execution path"}
    plan={"plan_id":ID,"status":"FROZEN_FOR_REVIEW_NO_FORMAL_RUN","formal_development_authorized":False,
        "research_question":"Do either of two fixed equal-rank fusions add ranking value over unchanged TabICL alone?",
        "previous_round":{"id":"tabicl_round10_20261025","status":previous["status"],"random_TabICL_mean":previous["candidate_random_mean_spearman"],
            "development_gates_pass":True,"confirmation_eligible":False,"audit":"reports/tabicl_round10_20261025/execution/independent_audit.json"},
        "dataset":deepcopy(old["dataset"]),"members":members,"arms":arms,"splits":splits,
        "member_provenance":{"TabICL":"configs/experiments/tabicl_round10_20261025/source_lock.json",
            "tree_factory":"scripts/reproduction/refresh_benchmark_20261021.py:make_model",
            "tree_features":"scripts/reproduction/refresh_features_20261021.py:sequence_blocks",
            "P12":"scripts/reproduction/tabicl_round10_20261025/common.py:p12",
            "original_first_three":"evidence/refresh_20261021/reports/frozen_recipes.json:recipes[:3]",
            "XGB_compact_input":"same P12 implementation as audited round10, representing the active design coordinates of original P; no return to legacy141nt features",
            "refit":"every new seed rebuilds all four current-training contexts/models; previous fitted models, transforms and predictions are not reused"},
        "fusion":{"member_rank":"rankdata(member_original_unrounded_prediction,method='average')/current_query_count; lower is better",
            "F_TX":"(rank_T + rank_XGB)/2","F_T3":"(rank_T + rank_XGB + rank_CAT + rank_RF)/4",
            "original_reference":"(rank_XGB + rank_CAT + rank_RF)/3",
            "rank_input":"TabICL is first reduced to its fixed eight-view inverse-scaled mean; it then contributes exactly one member rank",
            "four_member_rule":"do not treat the original three-member fused score as one member or rerank it; each original individual contributes exactly1/4",
            "score_unit":"relative_ranking_score","energy_MAE_RMSE":False,
            "query_alignment":"canonical_index and candidate_id align all members over the identical complete query set before ranking; no test labels used",
            "strata":"build all three fusion scores on full outer query set, then subset by distance; do not rerank constituent predictions within distance strata",
            "fitted_weights":False,"weight_search":False,"additional_candidate_formulas":False},
        "training_only_processing":deepcopy(old["training_only_processing"]),
        "tree_preprocessing":deepcopy(old["mainline_controls"]),
        "selection":{"inner_search":"none: every member and fusion coefficient fixed","outer_tests":"evaluation only; no weight, view, feature, layer or model-parameter selection"},
        "evaluation":{"primary_endpoint":"random outer-test paired Spearman gain vs same-split TabICL alone",
            "primary_comparisons":[["F_TX","T_TABICL"],["F_T3","T_TABICL"]],
            "multiplicity":{"family_size":2,"method":"Bonferroni paired percentile-bootstrap intervals","two_sided_level":.975,"resamples":20000,"rng_seed":2026102511,"paired_resampling":"same30-seed bootstrap index draws for both candidates"},
            "spearman":old["evaluation"]["spearman"],"top_ties":old["evaluation"]["top_ties"],
            "top10_recall":old["evaluation"]["top10_recall"],"best10_regret":old["evaluation"]["best10_regret"],
            "energy_errors":"MAE/RMSE on original float64 truth for the four energy members only; all three rank fusions have no energy error",
            "distance":old["evaluation"]["distance"],"paired_reports":"mean, median, adjusted interval, wins/ties/losses; absolute differences<=1e-12 are ties",
            "secondary":"both candidates vs original fusion and fixed XGB, motif and distance strata:95% descriptive intervals, no substitute for primary gate",
            "mean_interval":"marginal95% percentile-bootstrap mean Spearman interval;0.60 threshold is on the arithmetic mean, not on its interval lower bound",
            "unit":"paired splits of one fixed sequence table; not independent datasets or external validation"},
        "development_gate":gates,"cost":cost,"budget":budget,
        "confirmation":{"formal_authorization_in_this_task":False,"maximum_workflows":1,
            "entry":"all development outputs/audits complete; this candidate passes every frozen gain/top/motif/cost gate AND its random mean Spearman>=0.60",
            "mean_spearman_min":.60,"candidate_scope":"eligibility is evaluated separately; another candidate need not show benefit, but all planned outputs and shared-member audits must be complete",
            "if_two_eligible":"larger random mean Spearman; if within0.001 choose lower median complete per-flow cost; if cost tied within1e-12 choose F_TX",
            "random_mean_tie_tolerance":.001,"cost_tie_tolerance_seconds":1e-12,"final_tie_preference":"F_TX",
            "execution":"report qualification only; any100-seed confirmation requires a subsequent explicit authorization",
            "confirmation_outputs":["T_TABICL","B_XGB","B_CAT","B_RF","B_FUSION","one_selected_candidate"],
            "repeat":"rebuild every member from current-training rows on122001-122100 with exactly frozen equal coefficients and all member configs",
            "multiplicity":"retain97.5% interval and family size2 for the selected comparison; do not loosen correction after development selection",
            "acceptance":"same random gain/win/top/regret/cost gates, audited100-seed mean>=0.60, retain development motif guards; no parameter or weight change",
            "no_eligible":"end round and retain current XGB+P12/original fusion mainline without added search or training"},
        "stopping":{"no_interim_efficacy_adaptation":True,"finish_all60_for_valid_evidence":True,
            "member_failure":"preserve failure and all pending outputs; no missing-member substitution, reduced-seed averaging or rescoring missing predictions as zero",
            "budget_failure":budget["runtime_failure"],"no_posthoc_methods":True},
        "implementation_and_audit":{"future_runner":"scripts/run_experiment.py","future_source_namespace":"scripts/reproduction/"+ID+"/",
            "future_run_prefix":ID+"_","future_evidence_directory":"evidence/"+ID+"/","report_directory":"reports/"+ID+"/",
            "preserve_upstream":True,"reuse_PASS":"reuse unchanged round10 member/label-isolation checks; new checks target two-member/four-individual-member formulas, ID alignment, query-batch semantics, full-member costs and two-comparison decisions",
            "new_implementation_checks":["synthetic member arrays distinguish four-individual equal weighting from TabICL-plus-old-fusion weighting",
                "permuted member CSV rows align back to candidate IDs before aggregation","ties use average member ranks and frozen canonical-index top rules",
                "rank-fusion scores never enter energy MAE/RMSE","every logical flow is charged all required members despite physical reuse",
                "both corrected30-seed primary comparisons, ratio-before-median and100-seed eligibility verified independently"],
            "all_prediction_audit":"reconstruct all420 outputs from member predictions and original truth; rebuild all fusion ranks before metrics, audit exact splits/train states and distance strata",
            "independent_gpu_development_replay_seeds":[121001,121015,121030,123001,123015,123030],
            "independent_gpu_confirmation_replay_seeds":[122001,122025,122050,122075,122100],
            "saved_tree_audit":"repredict all180 saved development tree models without refitting;300 for conditional confirmation",
            "gpu_replay_tolerance":{"absolute":1e-4,"relative":1e-5,"original_predictions_remain_metric_source":True},
            "planning_validation":"static definitions, asset paths, data authority, disjoint seed inventory and budget arithmetic only; zero model fits/forwards"},
        "scope":{"planning_only":True,"models_loaded":False,"model_forwards":0,"formal_development_started":False,
            "scheduled_monitoring":False,"algorithm_stage_authorized":False,"real_GBSA_MD_wetlab":False,
            "excluded":["member parameter/view/checkpoint changes","learned or searched fusion weights","new members or features","dock or target-derived features","old141nt models/data","budget expansion"],
            "stage":"surrogate_model; algorithm qualification still requires separately authorized100-seed mean>=0.60 and full acceptance"}}
    CONFIG.mkdir(parents=True);REPORT.mkdir(parents=True,exist_ok=True)
    dump(CONFIG/"frozen_plan.json",plan);dump(CONFIG/"members.json",members)
    dump(CONFIG/"environment_lock.json",read(UPSTREAM/"environment_lock.json"))
    dump(CONFIG/"seed_manifest.json",{"plan_id":ID,"seeds":SEEDS,"inventory":seed_inventory})
    dump(CONFIG/"resource_budget.json",budget)
    for phase,split in splits.items():
        development=phase.startswith("development")
        output_arms=[arm["id"] for arm in arms] if development else ["T_TABICL","B_XGB","B_CAT","B_RF","B_FUSION","one_selected_candidate"]
        dump(CONFIG/(phase+".json"),{"status":"RESERVED_NOT_AUTHORIZED","runnable":False,"dataset_id":active["dataset_id"],
            "plan":"configs/experiments/"+ID+"/frozen_plan.json","phase":phase,"split":split,
            "output_arms":output_arms,"expected_output_rows":(210 if development else 600),
            "future_run_id":ID+"_"+phase,"future_runner":"scripts/run_experiment.py",
            "future_entrypoint":"scripts/reproduction/"+ID+"/benchmark.py"})
    with (CONFIG/"recipes.csv").open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=["recipe_id","kind","members","coefficients","score_unit","promotable"]);writer.writeheader()
        for arm in arms:
            fusion="rank_fusion" in arm["kind"]
            writer.writerow({"recipe_id":arm["id"],"kind":arm["kind"],"members":";".join(arm.get("members",[arm["id"]])),
                "coefficients":";".join(str(v) for v in arm.get("weights",[1])),
                "score_unit":"normalized_rank" if fusion else "gbsa","promotable":arm["promotable"]})
    assert [a["id"] for a in arms if a["promotable"]]==["F_TX","F_T3"]
    assert all(abs(sum(a["weights"])-1)<1e-12 for a in arms if "weights" in a)
    assert plan["evaluation"]["primary_comparisons"]==[["F_TX","T_TABICL"],["F_T3","T_TABICL"]]
    assert members["T_TABICL"]["public_model"]==old["public_model"]
    assert budget["development_outputs"]==60*len(arms)==420
    assert budget["development_tabicl_predict_calls_total_max"]==60+30+6
    assert budget["development_tabicl_logical_views_total_max"]==96*8
    assert budget["confirmation_tabicl_predict_calls_total_max"]==100+100+5
    assert budget["confirmation_outputs_max"]==100*6
    assert not plan["formal_development_authorized"] and not plan["scope"]["scheduled_monitoring"]
    dump(REPORT/"planning_acceptance.json",{"status":"PASS_STATIC_PLAN_ONLY","plan_id":ID,
        "prior_prediction_audit":"PASS","prior_summary_audit":"PASS","candidate_flows":2,"member_models":4,
        "development_splits":60,"development_output_cells":420,"primary_comparisons":2,"adjusted_interval_level":.975,
        "seed_config_files_examined":seed_inventory["existing_config_files_examined"],"seed_overlaps":[],
        "data_identity":"active pointer and registry agree with audited round10; sequence/ID columns only read",
        "member_definitions_unchanged":True,"model_loads":0,"model_fits":0,"model_forwards":0,
        "remote_resources_checked":False,"resource_basis":"audited round10 actual costs; live load check deferred to separately authorized launch",
        "formal_development_started":False,"confirmation_started":False,"scheduled_monitoring_created":False})
    print(json.dumps({"status":"PASS_STATIC_PLAN_ONLY","plan_id":ID,"candidates":["F_TX","F_T3"],
        "seed_inventory_files":seed_inventory["existing_config_files_examined"],"models_run":0}))


if __name__=="__main__":main()
