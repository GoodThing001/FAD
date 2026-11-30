"""Regression test for native dataclass versus frozen JSON configuration equality."""
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
import json
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from scripts.reproduction.tabpfn_round12_20261025.common import plan,save_json
from scripts.reproduction.tabpfn_round12_20261025.model import validate_fit as original_validation
from scripts.reproduction.tabpfn_round12_20261025.model_runtime_20261026 import validate_fit as corrected_validation


def main():
    spec=plan()['public_model'];sys.path.insert(0,str(ROOT/spec['source_path']/'src'))
    from tabpfn.inference_config import InferenceConfig
    from tabpfn.constants import ModelVersion
    from tabpfn.preprocessing.modality_detection import detect_feature_modalities
    config=InferenceConfig.get_default('regression',ModelVersion.V2).override_with_user_input_and_resolve_auto(spec['inference_overrides'])
    raw=np.tile(np.arange(4),(64,1));raw[:,0]=np.arange(64);y=np.arange(64,dtype=float)
    schema=detect_feature_modalities(raw,None,min_samples_for_inference=100,max_unique_for_category=30,
                                   min_unique_for_numerical=0,provided_categorical_indices=[])
    model=SimpleNamespace(inferred_feature_schema_=schema,n_estimators_=8,models_=[SimpleNamespace(training=False)],
        executor_=SimpleNamespace(kv_caches=[None]*8,ensemble_members=[SimpleNamespace(X_train=raw,y_train=y)]*8),
        fit_mode='fit_with_cache',y_train_mean_=float(y.mean()),y_train_std_=float(y.std()),inference_config_=config)
    try:original_validation(model,raw,y)
    except ValueError as error:assert str(error)=='resolved_fixed_inference_configuration'
    else:raise AssertionError('original_representation_mismatch_not_reproduced')
    corrected_validation(model,raw,y)
    config.MIN_UNIQUE_FOR_NUMERICAL_FEATURES=1
    try:corrected_validation(model,raw,y)
    except ValueError as error:assert str(error)=='resolved_fixed_inference_configuration'
    else:raise AssertionError('scientific_parameter_difference_must_still_fail')
    config.MIN_UNIQUE_FOR_NUMERICAL_FEATURES=0
    actual=asdict(config);expected=spec['resolved_inference_config']
    differences={key:{'native':repr(value),'frozen_JSON':repr(expected[key]),
                 'native_type':type(value).__name__,'frozen_type':type(expected[key]).__name__}
                 for key,value in actual.items() if value!=expected[key]}
    assert json.loads(json.dumps(actual))==expected
    save_json(ROOT/'reports/tabpfn_round12_20261025/execution/configuration_diagnosis.json',{
        'status':'PASS_IMPLEMENTATION_CORRECTION_ZERO_MODEL_CALLS','native_JSON_differences':differences,
        'semantically_equal_after_JSON_serialization':True,'changed_numeric_parameter_still_rejected':True,
        'new_source':'scripts/reproduction/tabpfn_round12_20261025/model_runtime_20261026.py',
        'original_runtime_source_preserved':True,'weight_or_model_parameters_changed':False,
        'model_weights_loaded':False,'new_model_fits':0,'new_model_predict_calls':0})
    print(json.dumps({'status':'PASS','new_model_calls':0,'differences':differences}))


if __name__=='__main__':main()
