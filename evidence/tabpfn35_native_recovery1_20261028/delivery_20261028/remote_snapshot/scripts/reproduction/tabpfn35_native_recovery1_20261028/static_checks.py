from pathlib import Path
import sys,inspect,json,time
import numpy as np
from .common import ROOT,CFG,OUT,read,write,plain

def main():
    sys.path.insert(0,str(ROOT/'external/tabpfn35_native_recovery1_20261028/TabPFN-c70b6ef0488858d32244c52222abfc0c5be207d6/src'))
    import torch
    from tabpfn import TabPFNRegressor
    from tabpfn.constants import ModelVersion
    from tabpfn.preprocessing.modality_detection import detect_feature_modalities
    from tabpfn.preprocessing.datamodel import FeatureModality
    from tabpfn.preprocessing.clean import clean_data,clean_data_transform
    z=np.load(OUT/'synthetic_inputs.npz');results={}
    for flow in ['P','C']:
        x=z['P12'][:1603] if flow=='P' else z['C12'][:1603];cat=[] if flow=='P' else list(range(12))
        schema=detect_feature_modalities(x,feature_names=None,provided_categorical_indices=cat,min_samples_for_inference=100,max_unique_for_category=100,min_unique_for_numerical=0 if flow=='P' else 20,min_cardinality_for_text=20)
        assert schema.indices_for(FeatureModality.CATEGORICAL)==cat
        cleaned,encoder,schema=clean_data(x,feature_schema=schema)
        if flow=='C':
            sample=x.copy();sample[sample=='U']='G';sc=detect_feature_modalities(sample,feature_names=None,provided_categorical_indices=cat,min_samples_for_inference=100,max_unique_for_category=100,min_unique_for_numerical=20,min_cardinality_for_text=20)
            cx,enc,_=clean_data(sample,feature_schema=sc);query=sample[:1].copy();query[0,0]='U';unknown=clean_data_transform(query,cat_indices=cat,ord_encoder=enc)
            assert unknown[0,0]==-1
        est=TabPFNRegressor.create_default_for_version(ModelVersion.V3_5,model_path=str(ROOT/'external/tabpfn35_native_recovery1_20261028/tabpfn-v3.5-20260909.safetensors'),n_estimators=8,inference_precision=torch.float32,fit_mode='fit_preprocessors',tuning_config=None,random_state=7,categorical_features_indices=cat,inference_config={'MIN_UNIQUE_FOR_NUMERICAL_FEATURES':0} if flow=='P' else None,device='cuda:0')
        assert not hasattr(est,'models_') and est.n_estimators==8 and est.tuning_config is None and est.inference_precision==torch.float32
        results[flow]={'declared_categories':cat,'inferred_schema':plain(schema),'kwargs':plain(est.get_params()),'weights_not_loaded':True}
    assert plain((None,))==plain([None]) and plain(None) is None and plain([None])!=plain(None)
    write(OUT/'native_static_checks.json',{'status':'PASS_NATIVE_SCHEMA_FACTORY_CONFIG_NO_WEIGHT_LOADING','flows':results,'C12_unknown_base_encoded':-1,'model_contexts':0,'predicts':0,'dtype_container_semantic_check':True})
    print(json.dumps({'status':'PASS_NATIVE_SCHEMA_FACTORY_CONFIG_NO_WEIGHT_LOADING','contexts':0,'predicts':0}))
if __name__=='__main__':main()
