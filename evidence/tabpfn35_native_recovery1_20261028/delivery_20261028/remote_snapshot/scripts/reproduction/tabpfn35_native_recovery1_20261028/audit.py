"""Independent saved-array checks; no foundation-model import or calls."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata,pearsonr
from .common import ROOT,CFG,OUT,read,write


def recompute(y,p,ids):
    a=sorted(range(len(y)),key=lambda i:(float(y[i]),str(ids[i])));b=sorted(range(len(p)),key=lambda i:(float(p[i]),str(ids[i])));k=int(np.ceil(len(y)*.1))
    return {'spearman':0. if np.ptp(p)==0 else float(pearsonr(rankdata(y),rankdata(p))[0]),'top10_recall':len(set(a[:k])&set(b[:k]))/k,'best10_regret':float(np.min(y[np.array(b[:10])])-np.min(y)),'MAE':float(np.mean(np.abs(y-p))),'RMSE':float(np.sqrt(np.mean((y-p)**2)))}

def audit_action(spec,plan):
    f=OUT/'actions'/spec['id'];assert (f/'COMPLETE.json').exists();z=np.load(f/'input_indices_and_truth.npz');training=np.load(f/'training_input.npz');contract=read(f/'fitted_contract_actual.json');flow=spec['flow']
    if spec['stage']!='synthetic':
        data=pd.read_csv(ROOT/plan['data_path']);split=next(s for s in read(CFG/'shared_outer_splits.json') if s['seed']==spec['seed']);test=np.array(split['test']);train=np.array(split['train'])
        if spec['stage']=='cold' and spec['query_rows']==1:test=test[:1]
        assert np.array_equal(z['train'],train) and np.array_equal(z['test'],test) and np.array_equal(z['truth'],data.gbsa.to_numpy()[test]) and np.array_equal(z['candidate_id'],data.candidate_id.to_numpy(dtype=str)[test])
        assert np.array_equal(training['y'],data.gbsa.to_numpy()[train])
        if spec['phase']=='group':assert not set(data.Sequence.str.slice(114,119)[train])&set(data.Sequence.str.slice(114,119)[test])
    variants=['original','single','changed'] if spec['stage']=='synthetic' else ['original'];max_error=0.
    for variant in variants:
        a=np.load(f/variant/'prediction.npz');pred=a['prediction'];actual=read(f/variant/'forward_precision_actual.json');assert np.isfinite(pred).all() and actual['views']==8 and actual.get('training_state_isolated',actual['training_snapshot_unchanged'])
        if flow=='T':
            assert a['raw_views'].shape==(8,len(pred));expected=a['raw_views'].mean(0)
            assert np.allclose(a['scaled_views']*a['target_scale']+a['target_mean'],a['raw_views'],atol=1e-6,rtol=1e-6)
        else:
            probs=a['mean_bucket_probabilities'];expected=probs@a['bucket_means'];log=a['aggregate_logits'];mass=np.exp(log-np.max(log,axis=-1,keepdims=True));mass/=mass.sum(-1,keepdims=True)
            assert a['view_means'].shape==(8,len(pred)) and probs.shape[0]==len(pred)
            assert np.allclose(mass@a['bucket_means'],pred,atol=1e-5,rtol=1e-5) and np.allclose(a['view_means'].mean(0),pred,atol=1e-5,rtol=1e-5)
            assert all(not row['grad_enabled'] and not row['autocast_enabled'] and all(dtype=='torch.float32' for dtype in row['float_input_dtypes']) for row in actual['observations'])
            assert actual['parameter_dtypes']==['torch.float32']
        max_error=max(max_error,float(np.max(abs(expected-pred))));assert np.allclose(expected,pred,atol=1e-5,rtol=1e-5)
    if flow!='T':
        from .state_record import load_snapshot,differences,classify_changes
        for variant in variants:
            vdir=f/variant;before=load_snapshot(vdir,'state_before');after=load_snapshot(vdir,'state_after');recorded=load_snapshot(vdir,'state_differences');diff=differences(before,after);recomputed=classify_changes(before,after,diff,read(vdir/'CPU_validation_events.json'),read(vdir/'GPU_training_prefix_provenance.json'));assert recomputed['training_state_isolated'] and len(diff)==len(recorded['all_field_differences'])
            gpu=load_snapshot(vdir,'GPU_training_fits');assert all(e['rows']==e['expected_training_rows'] and not e['differences_from_training_baseline'] for e in gpu)
        assert contract['categorical_indices']==([] if flow=='P' else list(range(12)))
        if flow=='C':assert contract['ordinal_categories']==[sorted(set(training['X'][:,i])) for i in range(12)]
        else:assert contract['expanded_inference_config']['MIN_UNIQUE_FOR_NUMERICAL_FEATURES']==0
        raw=np.load(f/'validated_training_y.npz')['y'];assert np.allclose([raw.mean(),raw.std()+1e-20],[contract['target_mean'],contract['target_scale']],atol=1e-12,rtol=1e-12)
        assert np.array_equal(raw,training['y'].astype(raw.dtype))
    else:
        raw=training['y'].astype(np.float32).astype(float);assert np.allclose([raw.mean()],[*contract['target_mean']],atol=1e-12,rtol=1e-12) and np.allclose([raw.std()],[*contract['target_scale']],atol=1e-12,rtol=1e-12)
    if spec['stage']!='synthetic' and len(z['test'])>1:
        pred=np.load(f/'original/prediction.npz')['prediction'];expected=recompute(z['truth'],pred,z['candidate_id']);actual=read(f/'metrics.json');assert all(abs(expected[k]-actual[k])<1e-10 for k in expected)
    w=read(f/'weight_no_update.json');assert w['optimizer_calls']==0
    write(f/'independent_array_audit.json',{'status':'PASS_SAVED_ACTION_ARRAYS','id':spec['id'],'max_mean_reconstruction_error':max_error,'additional_model_calls':0})
    return {'id':spec['id'],'status':'PASS','max_mean_reconstruction_error':max_error}


def audit_all(plan):
    schedule=read(OUT/'action_schedule.json');results=[audit_action(spec,plan) for spec in schedule.values()]
    main=[s for s in schedule.values() if s['stage']=='main'];repeat=[s for s in schedule.values() if s['stage']=='repeat'];pairs=[]
    for s in repeat:
        prefix=f"main_{s['phase']}_{s['seed']}_{s['flow']}";a=np.load(OUT/'actions'/s['id']/'original/prediction.npz')['prediction'];b=np.load(OUT/'actions'/prefix/'original/prediction.npz')['prediction'];err=float(np.max(abs(a-b)))
        value={'repeat':s['id'],'main':prefix,'max_abs_prediction_difference':err,'within_frozen_tolerance':bool(np.allclose(a,b,atol=1e-5,rtol=1e-5))};pairs.append(value)
        write(OUT/'repeat_comparison_progress.json',pairs)
        assert value['within_frozen_tolerance']
    calls=read(OUT/'call_ledger.json');assert calls['contexts_attempted']==calls['contexts_completed']==220 and calls['predicts_attempted']==226 and calls['predicts_completed']==225 and calls['logical_views_charged']==1808 and calls['logical_views_completed']==1800
    assert len(main)==180 and len(repeat)==18
    write(OUT/'independent_repeats.json',{'status':'PASS_18_COMPLETE_REPEATS','pairs':pairs,'model_calls_already_in_budget':18,'new_audit_model_calls':0})
    write(OUT/'independent_array_audit.json',{'status':'PASS_COMPLETE_SAVED_ARRAY_MATRIX','actions':219,'main_outputs':180,'synthetic_contexts':3,'synthetic_predicts':9,'repeat_contexts':18,'cold_contexts':18,'maximum_output_reconstruction_error':max(v['max_mean_reconstruction_error'] for v in results),'additional_model_calls':0})
    return results
