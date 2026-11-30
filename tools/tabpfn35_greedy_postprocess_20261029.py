"""Complete saved-record provenance and lightweight delivery projections."""
from pathlib import Path
import json,time,sys,resource
import numpy as np,pandas as pd
ROOT=Path('/home/hzeng/project/FAD_REFRESH_20261021');sys.path.insert(0,str(ROOT));TAG='tabpfn35_vs_tabicl_greedy_20261029'
from scripts.reproduction.tabpfn35_vs_tabicl_greedy_20261029.common import CFG,OUT,read,write,representations
assert (ROOT/'runs'/f'{TAG}_execution'/'DONE').exists() and read(OUT/'runner_lifecycle.json')['return_code']==0
start=time.time();cpu=time.process_time();dest=OUT/'delivery_review';assert not (dest/'postprocess_complete.json').exists();plan=read(CFG/'frozen_plan.json');schedule=read(CFG/'schedule.json');data=pd.read_csv(ROOT/plan['data_path']);real_codes,real_p12,real_c12=representations(data.Sequence,plan['positions_1based']);real_ids=data.candidate_id.to_numpy(dtype=str);real_y=data.gbsa.to_numpy(float);synthetic=np.load(OUT/'synthetic_inputs.npz');manifest=[];checked=0
for spec in schedule:
    folder=OUT/'actions'/spec['id'];q=np.load(folder/'request_inputs.npz')
    if spec['stage']=='synthetic':codes=synthetic['codes'];p12=synthetic['P12'];c12=synthetic['C12'];ids=synthetic['ids'];truth=synthetic['y']
    else:codes,p12,c12,ids,truth=real_codes,real_p12,real_c12,real_ids,real_y
    indices=q['training_indices'];x=p12 if spec['arm']=='T' else c12
    assert np.array_equal(q['training_codes'],codes[indices]) and np.array_equal(q['training_ids'],ids[indices]) and np.array_equal(q['training_y'],truth[indices]) and np.array_equal(q['train_X'],x[indices])
    for name in spec['predict_kinds']:
        qi=q['indices_'+name];expected=codes[qi].copy()
        if name=='changed_pool':assert spec['stage']=='synthetic';expected[:,0]=(expected[:,0]+1)%4
        expected_x=np.eye(4,dtype=np.float32)[expected].reshape(len(qi),48) if spec['arm']=='T' else np.array(list('ACGU'))[expected]
        assert np.array_equal(q['codes_'+name],expected) and np.array_equal(q['ids_'+name],ids[qi]) and np.array_equal(q['query_'+name],expected_x)
        source=folder/name/'prediction.npz';z=np.load(source)
        keep=['prediction','raw_views','scaled_views','target_mean','target_scale'] if spec['arm']=='T' else ['prediction','view_means','raw_borders','bucket_means']
        projected=OUT/'delivery_predictions'/spec['id']/(name+'.npz');projected.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(projected,**{k:z[k] for k in keep})
        manifest.append({'action':spec['id'],'query':name,'original_entry':str(source.relative_to(ROOT)),'projection_entry':str(projected.relative_to(ROOT)),'retained_fields':keep,'omitted_fields_retained_in_full_archive':[k for k in z.files if k not in keep],'original_bytes':source.stat().st_size,'projection_bytes':projected.stat().st_size,'kind':'lossless field subset; not a substitute for full native-distribution audit'})
    checked+=1
assert checked==466 and len(manifest)==802
write(dest/'prediction_projection_manifest.json',manifest)
cross_cost=[]
for stage,seeds in [('main',plan['seeds']),('repeat',plan['repeat_seeds'])]:
    for seed in seeds:
        folder=OUT/'episodes'/stage/str(seed);e=read(folder/'COMPLETE.json');arms=[read(folder/a/'cold_replay_cost.json') for a in ['T','C']];model=[read(OUT/'actions'/s['id']/'physical_process_cost.json') for s in schedule if s['stage']==stage and s['seed']==seed and s['arm']!=s['selected_by']]
        remainder=e['full_episode_wall_seconds']-sum(a['full_cold_replay_wall_seconds'] for a in arms)
        cross_cost.append({'stage':stage,'seed':seed,'full_episode_wall_seconds_parent':e['full_episode_wall_seconds'],'sum_two_complete_cold_arm_seconds_nested':sum(a['full_cold_replay_wall_seconds'] for a in arms),'cross_and_episode_controller_seconds_derived':remainder,'two_cross_model_worker_seconds_nested':sum(m['full_process_wall_seconds'] for m in model),'cross_preparation_combination_record_seconds_derived':remainder-sum(m['full_process_wall_seconds'] for m in model),'scope':'difference of measured intervals, not an independent cold cross deployment timer; do not add nested values'})
pd.DataFrame(cross_cost).to_csv(dest/'cross_evaluation_and_controller_costs.csv',index=False)
lifecycle=read(OUT/'runner_lifecycle.json');physical=pd.read_csv(OUT/'physical_action_costs.csv');assert lifecycle['full_runner_and_waited_descendants_CPU_seconds']>=physical.full_child_CPU_seconds.sum()
write(dest/'postprocess_complete.json',{'status':'PASS_CANONICAL_FEATURE_PROVENANCE_AND_COST_SCOPE','contexts_checked':checked,'prediction_projections':len(manifest),'model_calls_added':0,'wall_seconds':time.time()-start,'CPU_seconds':time.process_time()-cpu,'self_peak_RSS_GiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20,'runner_lifecycle':lifecycle,'full_native_arrays_retained':True,'projection_requires_full_archive_for_probability_matrices':True})
print(json.dumps({'status':'PASS_CANONICAL_FEATURE_PROVENANCE_AND_COST_SCOPE','contexts':checked,'predicts':len(manifest),'model_calls_added':0}))
