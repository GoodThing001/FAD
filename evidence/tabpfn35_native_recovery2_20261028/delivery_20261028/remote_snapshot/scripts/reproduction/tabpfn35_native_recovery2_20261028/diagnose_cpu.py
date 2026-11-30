"""CPU-only diagnosis of native preprocessing bookkeeping and comparison semantics."""
from pathlib import Path
import sys,numpy as np
from .common import ROOT,OUT,write
from .state_record import freeze,differences,save_snapshot

def main():
    sys.path.insert(0,str(ROOT/'external/tabpfn35_native_20261028/TabPFN-c70b6ef0488858d32244c52222abfc0c5be207d6/src'))
    from tabpfn.preprocessing.steps.encode_categorical_features_step import EncodeCategoricalFeaturesStep
    from tabpfn.preprocessing.datamodel import FeatureSchema
    z=np.load(OUT/'synthetic_inputs.npz');x=z['P12'][:1603];query=z['P12'][1603:];step=EncodeCategoricalFeaturesStep('ordinal_shuffled',random_state=3660937517);schema=FeatureSchema.from_only_categorical_indices([],48)
    step.fit_transform(x,schema);before=freeze(step);step.transform(query);after=freeze(step);diff=differences(before,after)
    save_snapshot(OUT/'CPU_diagnosis','before',before);save_snapshot(OUT/'CPU_diagnosis','after',after);write(OUT/'CPU_diagnosis/differences.json',diff)
    assert {r['path'] for r in diff}=={'$.fields.n_added_columns_','$.fields.modality_added_'} and all(r['kind']=='added' and r['after'] is None for r in diff)
    assert not differences(float('nan'),float('nan'))
    src={'a':np.array([1.,np.nan]),'b':{'x':2.}};snap=freeze(src);src['a'][0]=8;src['b']['x']=4
    assert snap['a'][0]==1 and snap['b']['x']==2 and len(differences(snap,freeze(src)))==2
    cycle={};cycle['self']=cycle;assert freeze(cycle)['self']['cycle_reference']=='$'
    # Real training changes remain visible, including CPU scalar and array statistics.
    assert differences({'mean_':1.},{'mean_':2.})[0]['path']=='$.mean_'
    from scripts.reproduction.tabpfn35_native_20261028.adapters import compare_snapshots
    assert not compare_snapshots(float('nan'),float('nan'))
    write(OUT/'CPU_diagnosis/complete.json',{'status':'PASS_CPU_RECORD_DIAGNOSIS_NO_MODEL_CALLS','native_transform_fields_added':diff,'old_comparator_scalar_NaN_equal':False,'NaN_present_in_original_failed_state':'not preserved; not established as root cause','shallow_copy_or_cycle_actual_failure_evidence':'not established','native_metadata_cause':'CPU reproduces deferred validation fields; replacement full context must establish actual differing paths','contexts':0,'predicts':0,'model_weights_loaded':False})
    print('PASS_CPU_RECORD_DIAGNOSIS_NO_MODEL_CALLS')
if __name__=='__main__':main()
