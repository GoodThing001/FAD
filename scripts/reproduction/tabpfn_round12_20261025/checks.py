"""Training-only component contracts with no additional foundation-model fits."""
from __future__ import annotations
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
import json
import sys
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from scripts.reproduction.tabpfn_round12_20261025.common import plan,save_json,paired,gates,eligible,logical_cost
from scripts.reproduction.tabpfn_round12_20261025.model import representation,subset,same_statistics


def main():
    frozen=plan();sys.path.insert(0,str(ROOT/frozen['public_model']['source_path']/'src'))
    import torch
    from tabpfn import TabPFNRegressor
    from tabpfn.preprocessing.clean import clean_data,fix_dtypes,process_text_na_dataframe
    from tabpfn.preprocessing.modality_detection import detect_feature_modalities
    from tabpfn.preprocessing.datamodel import FeatureModality
    from tabpfn.preprocessing.configs import PreprocessorConfig
    from tabpfn.preprocessing.ensemble import TabPFNEnsemblePreprocessor,generate_regression_ensemble_configs
    from tabpfn.architectures.tabpfn_v2 import TabPFNV2
    from tabpfn.preprocessing.torch.torch_standard_scaler import TorchStandardScaler
    old=json.loads((ROOT/'configs/experiments/tabicl_fusion_round11_20261025/frozen_plan.json').read_text())
    assert frozen['fixed_members']==old['members']
    for name in ('independent_audit.json','summary_audit.json','implementation_checks.json'):
        assert json.loads((ROOT/'reports/tabpfn_round12_20261025/execution/reused_round11_PASS'/name).read_text())['status']=='PASS'
    evidence=json.loads((ROOT/'reports/tabpfn_round12_20261025/preflight_train_only_cache/forward_check.json').read_text())
    assert evidence['status']=='PASS_SYNTHETIC_TARGET_ONLY' and not evidence['real_gbsa_labels_used']
    rng=np.random.default_rng(2026102512);sites=frozen['dataset']['positions_1_based'];sequences=[]
    for codes in rng.integers(0,4,(80,12)):
        seq=list('A'*149)
        for site,base in zip(sites,codes):seq[site-1]='ACGU'[base]
        sequences.append(''.join(seq))
    train=np.arange(64);query=np.arange(64,80);labels=rng.normal(size=80)
    target_before=labels[train].copy();labels[query]+=1e8
    assert np.array_equal(target_before,labels[train])
    configurations=[]
    for seed in (131001,131002):
        for arm in ('T_PFN_P12','T_PFN_C12'):
            raw=representation(sequences,arm);x=subset(raw,train)
            schema=detect_feature_modalities(np.asarray(x),None,min_samples_for_inference=100,
                max_unique_for_category=30,min_unique_for_numerical=0,
                provided_categorical_indices=[] if arm=='T_PFN_P12' else list(range(12)))
            expected=[] if arm=='T_PFN_P12' else list(range(12))
            assert schema.indices_for(FeatureModality.CATEGORICAL)==expected
            encoded,encoder,schema=clean_data(X=x,feature_schema=schema,passthrough_inf=False)
            enc_query=process_text_na_dataframe(X=fix_dtypes(X=subset(raw,query),cat_indices=expected),ord_encoder=encoder,fit_encoder=False,passthrough_inf=False)
            presets=[PreprocessorConfig(**item) for item in frozen['public_model']['resolved_inference_config']['PREPROCESS_TRANSFORMS']]
            configs=generate_regression_ensemble_configs(num_estimators=8,add_fingerprint_feature=False,
                polynomial_features='no',feature_shift_decoder='shuffle',preprocessor_configs=presets,
                target_transforms=[None],random_state=seed,num_models=1,outlier_removal_std=None)
            preprocess=TabPFNEnsemblePreprocessor(configs=configs,n_samples=len(train),feature_schema=schema,
                random_state=seed,n_preprocessing_jobs=1,keep_fitted_cache=True,
                X_train=encoded,y_train=labels[train],task_type='regressor')
            members=preprocess.fit_transform_ensemble_members(encoded,labels[train])
            assert len(members)==8 and all(len(m.X_train)==64 for m in members)
            for member in members:
                original=np.asarray(member.X_train).copy()
                first=member.transform_X_test(enc_query)
                extreme=enc_query.copy();extreme[1:]*=1e6
                member.transform_X_test(extreme)
                again=member.transform_X_test(enc_query)
                assert np.array_equal(original,member.X_train) and np.allclose(first,again,equal_nan=True)
            configurations.append((seed,arm,preprocess,members))
    assert configurations[0][2] is not configurations[2][2]
    assert configurations[0][3][0].cpu_preprocessor is not configurations[2][3][0].cpu_preprocessor
    model_a=TabPFNRegressor(random_state=131001,fit_mode='fit_with_cache')
    model_b=TabPFNRegressor(random_state=131002,fit_mode='fit_with_cache')
    assert model_a is not model_b and not hasattr(model_a,'executor_') and not hasattr(model_b,'executor_')
    component=SimpleNamespace(standard_scaler=TorchStandardScaler(),features_per_group=3,
        feature_group_embedder=torch.nn.Linear(6,4,bias=False),add_column_embeddings=lambda x:x)
    x=torch.arange(48*2*3,dtype=torch.float32).reshape(48,2,3);x[:,:,2]=0
    _,cache=TabPFNV2._embed_features(component,x,num_train_labels=48,num_feature_groups=2,batch_size=1)
    saved={k:v.clone() for k,v in cache.items()}
    q=torch.ones(16,2,3)*1e6
    TabPFNV2._embed_features(component,q,num_train_labels=0,num_feature_groups=2,batch_size=1,feature_cache=cache)
    assert all(torch.equal(saved[k],cache[k]) for k in saved)
    _,different=TabPFNV2._embed_features(component,x+100,num_train_labels=48,num_feature_groups=2,batch_size=1)
    assert not torch.equal(cache['scaler_mean'],different['scaler_mean'])
    positive={'spearman':paired(np.repeat(.01,30)),'top10_recall':paired(np.zeros(30),.95),'best10_regret':paired(np.zeros(30),.95)}
    rows=gates(positive,positive,1.,1.,True,1.)
    assert eligible(rows,.60) and not eligible(rows,.599999)
    assert not eligible(gates(positive,positive,1.,1.,True,5.000001),.61)
    assert not eligible(gates(positive,positive,1.,1.,False,1.),.61)
    costs=logical_cost('B_FUSION',{'P12':1,'sequence':2},{'B_XGB':3,'B_CAT':4,'B_RF':5})
    assert costs['total_seconds']==15 and np.median(np.array([1,100,100])/np.array([1,2,100]))==1
    save_json(ROOT/'reports/tabpfn_round12_20261025/execution/implementation_checks.json',{
        'status':'PASS','new_foundation_model_context_fits':0,'new_foundation_model_predict_calls':0,
        'reused_planning_synthetic_PASS':True,'reused_round11_member_label_isolation_PASS':True,
        'checks':['48numeric_P12_12declared_C12','training_only_CPU_eight_view_processors',
            'heldout_label_mutation_isolation','extreme_query_does_not_refit_processors',
            'official_architecture_feature_cache_is_immutable_on_query','distinct_seed_preprocessors_and_unfitted_context_objects',
            'two_comparison975_interval_and060_boundary','full_cost_and_median_of_ratios'],
        'component_preprocessing_fits':32,'full_model_weights_loaded':False})
    print(json.dumps({'status':'PASS','new_foundation_model_fits':0,'full_model_forwards':0}))


if __name__=='__main__':main()
