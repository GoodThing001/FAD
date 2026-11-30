"""New fusion and decision contracts, reusing immutable member PASS evidence."""
from pathlib import Path
import hashlib
import json
import sys
import tempfile
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from scripts.reproduction.tabicl_fusion_round11_20261025.common import fusion,logical_cost,paired,gates,eligible,plan,save_json,metrics


def main():
    frozen=plan();old=json.loads((ROOT/"configs/experiments/tabicl_round10_20261025/frozen_plan.json").read_text())
    manifest=json.loads((ROOT/"runs/tabicl_round10_20261025_development_random/run_manifest.json").read_text())
    used=["scripts/reproduction/refresh_benchmark_20261021.py","scripts/reproduction/refresh_features_20261021.py",
          "scripts/reproduction/tabicl_round10_20261025/common.py","scripts/reproduction/tabicl_round10_20261025/model.py",
          "scripts/reproduction/rnafm_round9_20261025/common.py"]
    for relative in used:assert hashlib.sha256((ROOT/relative).read_bytes()).hexdigest()==manifest["source_manifest"]["files"][relative]
    for name in ("implementation_checks.json","evaluation_checks.json","independent_audit.json","summary_audit.json"):
        assert json.loads((ROOT/"reports/tabicl_fusion_round11_20261025/execution/reused_round10_PASS"/name).read_text())["status"]=="PASS"
    assert frozen["members"]["T_TABICL"]["public_model"]==old["public_model"]
    for arm,family in (("B_XGB","XGB"),("B_CAT","CatBoost"),("B_RF","RF")):
        assert frozen["members"][arm]["parameters"]==old["mainline_controls"][family]
    arrays={"T_TABICL":[0,1,2,3,4],"B_XGB":[4,3,2,1,0],"B_CAT":[1,0,3,4,2],"B_RF":[2,4,1,0,3]}
    frames={key:pd.DataFrame({"canonical_index":range(5),"candidate_id":["a","b","c","d","e"],"prediction":value}) for key,value in arrays.items()}
    correct=sum(rankdata(v)/5 for v in arrays.values())/4
    assert np.array_equal(fusion(frames,"F_T3"),correct)
    assert np.allclose(fusion(frames,"F_TX"),(rankdata(arrays["T_TABICL"])+rankdata(arrays["B_XGB"]))/10,atol=1e-15,rtol=0)
    wrong=(rankdata(arrays["T_TABICL"])/5+rankdata(fusion(frames,"B_FUSION"))/5)/2
    assert not np.allclose(correct,wrong)
    shuffled={key:value.sample(frac=1,random_state=3).reset_index(drop=True) if key!="T_TABICL" else value for key,value in frames.items()}
    assert np.array_equal(fusion(shuffled,"F_T3"),correct)
    broken=dict(frames);broken["B_RF"]=frames["B_RF"].iloc[:-1]
    try:fusion(broken,"F_T3")
    except ValueError:pass
    else:raise AssertionError("missing_member_candidate_must_fail")
    tied={k:v.copy() for k,v in frames.items()};tied["T_TABICL"]["prediction"]=[0,0,1,2,3]
    assert np.allclose(fusion(tied,"F_TX"),(rankdata([0,0,1,2,3])+rankdata(arrays["B_XGB"]))/10,atol=1e-15,rtol=0)
    features={"P12":1,"sequence":2,"assembly_B_CAT":.1,"assembly_B_RF":.2};seconds={"T_TABICL":3,"B_XGB":5,"B_CAT":7,"B_RF":11}
    assert logical_cost("F_TX",features,seconds)["total_seconds"]==9
    assert abs(logical_cost("F_T3",features,seconds)["total_seconds"]-29.3)<1e-12
    assert abs(logical_cost("B_FUSION",features,seconds)["total_seconds"]-26.3)<1e-12
    assert np.median(np.array([1,100,100])/np.array([1,2,100]))==1
    positive={"spearman":paired(np.repeat(.01,30)),"top10_recall":paired(np.zeros(30),.95),"best10_regret":paired(np.zeros(30),.95)}
    rows=gates(positive,positive,1.0,1.0,True)
    assert eligible(rows,.61) and not eligible(rows,.59)
    assert not eligible(gates(positive,positive,1.0,10.0001,True),.61)
    assert not eligible(gates(positive,positive,1.0,1.0,False),.61)
    assert abs(paired(np.repeat(.01,30))["ci_low"]-.01)<1e-12 and paired(np.zeros(30))["ties"]==30
    assert "mae" not in metrics(np.arange(5),correct,np.arange(5),False)
    from scripts.reproduction.tabicl_fusion_round11_20261025.benchmark import inputs,persist,finalize
    rng=np.random.default_rng(11);sequences=[]
    for index in range(64):
        sequence=list("A"*149)
        for site,base in zip(frozen["dataset"]["positions_1_based"],rng.choice(list("ACGU"),12)):sequence[site-1]=base
        sequences.append("".join(sequence))
    toy=pd.DataFrame({"Sequence":sequences,"candidate_id":[f"toy{i}" for i in range(64)],"gbsa":np.arange(64,dtype=float)})
    train,test,distance=inputs(toy,121001,"random")
    with tempfile.TemporaryDirectory() as directory:
        out=Path(directory);warm_values={}
        for name in arrays:
            pred=rng.normal(size=len(test));warm_values[name]=pred
            extra={"p12_feature_seconds":1,"member_cold_seconds":3,"warm_p12_seconds":.2,"warm_member_seconds":.3} if name=="T_TABICL" else {}
            persist(out,toy,"random",121001,name,train,test,distance,pred,extra)
        np.save(out/"tabicl_warm_121001.npy",warm_values.pop("T_TABICL"));np.savez(out/"tree_warm_121001.npz",**warm_values)
        save_json(out/"tree_costs_121001.json",{"features":{"sequence":2,"assembly_B_CAT":.1,"assembly_B_RF":.2},
            "cold_members":{"B_XGB":5,"B_CAT":7,"B_RF":11},"warm_features":{"sequence":.4,"assembly_B_CAT":.01,"assembly_B_RF":.02},
            "warm_members":{"B_XGB":.5,"B_CAT":.7,"B_RF":1.1}})
        smoke=finalize(121001,"random",toy,out)
        assert len(smoke)==7 and all(row["status"]=="PASS" for row in smoke)
        assert all("mae" not in row for row in smoke if row["recipe_id"] in ("B_FUSION","F_TX","F_T3"))
        assert all(row["total_seconds"]>29.29 for row in smoke if row["recipe_id"]=="F_T3")
    result={"status":"PASS","reused_member_and_label_isolation_PASS":True,"upstream_sources_unchanged":True,
        "new_checks":["two_and_four_individual_member_formulas","TabICL_is_one_member","candidate_id_alignment_and_missing_detection",
        "average_member_ties","all_member_cost_without_shared_fit_discount","median_of_seedwise_ratios",
        "two_comparison_975_bootstrap","complete_flow_and_060_eligibility","seven_output_synthetic_orchestration"],"model_fits":0,"model_forwards":0}
    save_json(ROOT/"reports/tabicl_fusion_round11_20261025/execution/implementation_checks.json",result)
    print(json.dumps(result))


if __name__=="__main__":main()
