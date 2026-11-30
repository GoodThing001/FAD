"""Independent saved-record reconstruction; no model or Torch imports."""
import time
import numpy as np,pandas as pd
from scipy.stats import rankdata,pearsonr
from .common import ROOT,CFG,OUT,read,write,representations
def metric(y,p,ids):
    a=sorted(range(len(y)),key=lambda i:(y[i],ids[i]));b=sorted(range(len(p)),key=lambda i:(p[i],ids[i]));k=int(np.ceil(len(y)/10))
    return {'spearman':float(pearsonr(rankdata(y),rankdata(p))[0]) if np.ptp(p) else 0.,'top10_recall':len(set(a[:k])&set(b[:k]))/k,'best10_regret':float(min(y[b[:10]])-min(y)),'MAE':float(np.abs(y-p).mean()),'RMSE':float(np.sqrt(np.square(y-p).mean()))}
def audit_action(spec,plan):
    folder=OUT/'actions'/spec['id'];assert (folder/'COMPLETE.json').exists();q=np.load(folder/'request_inputs.npz');train=np.load(folder/'training_input.npz');contract=read(folder/'fitted_contract_actual.json');assert len(train['indices'])==spec['known_rows'] and np.array_equal(train['y'],q['training_y']) and np.array_equal(train['X'],q['train_X'])
    calls=read(folder/'local_call_ledger.json');assert all(calls[k]==1 for k in ['contexts_attempted','contexts_returned','contexts_completed']);assert all(calls[k]==len(spec['predict_kinds']) for k in ['predicts_attempted','predicts_returned','predicts_completed']);error=0.
    assert not any(k in q.files for k in ['truth','holdout_y','pool_y','all_y'])
    for name in spec['predict_kinds']:
        d=folder/name;pred=np.load(d/'prediction.npz');p=pred['prediction'];precision=read(d/'forward_precision_actual.json');assert p.shape==(len(q['query_'+name]),) and np.isfinite(p).all() and precision['views']==8
        assert precision.get('training_state_isolated',precision.get('training_snapshot_unchanged'))
        if spec['arm']=='T':
            expected=pred['raw_views'].mean(0);assert pred['raw_views'].shape==(8,len(p));assert np.allclose(pred['scaled_views']*pred['target_scale']+pred['target_mean'],pred['raw_views'],atol=1e-6,rtol=1e-6)
        else:
            from .state_record import load_snapshot,differences,classify_changes
            a=load_snapshot(d,'state_before');b=load_snapshot(d,'state_after');diff=differences(a,b);check=classify_changes(a,b,diff,read(d/'CPU_validation_events.json'),read(d/'GPU_training_prefix_provenance.json'));assert check['training_state_isolated']
            fits=load_snapshot(d,'GPU_training_fits');assert fits and all(v['rows']==v['expected_training_rows'] and not v['differences_from_training_baseline'] for v in fits)
            assert precision['parameter_dtypes']==['torch.float32'] and all(not v['grad_enabled'] and not v['autocast_enabled'] and all(t=='torch.float32' for t in v['float_input_dtypes']) for v in precision['observations'])
            borders=pred['raw_borders'].astype(float);width=np.diff(borders);means=borders[:-1]+width/2;means[0]=borders[1]-width[0]/.6744897501960817*np.sqrt(2/np.pi);means[-1]=borders[-2]+width[-1]/.6744897501960817*np.sqrt(2/np.pi);expected=pred['mean_bucket_probabilities']@means
            assert pred['view_means'].shape==(8,len(p)) and np.allclose(pred['view_means'].mean(0),p,atol=1e-5,rtol=1e-5)
            logits=pred['aggregate_logits'];mass=np.exp(logits-logits.max(-1,keepdims=True));mass/=mass.sum(-1,keepdims=True);assert np.allclose(mass@pred['bucket_means'],p,atol=1e-5,rtol=1e-5)
        error=max(error,float(np.max(abs(expected-p))));assert np.allclose(expected,p,atol=1e-5,rtol=1e-5)
    if spec['arm']=='C':
        raw=np.load(folder/'validated_training_y.npz')['y'];assert np.array_equal(raw,train['y'].astype(raw.dtype));assert np.allclose([raw.mean(),raw.std()+1e-20],[contract['target_mean'],contract['target_scale']],atol=1e-12,rtol=1e-12);assert contract['categorical_indices']==list(range(12));assert contract['ordinal_categories']==[sorted(set(train['X'][:,i])) for i in range(12)]
    else:
        raw=train['y'].astype(np.float32).astype(float);assert np.allclose([raw.mean(),raw.std()],[contract['target_mean'][0],contract['target_scale'][0]],atol=1e-12,rtol=1e-12)
    w=read(folder/'weight_no_update.json');assert w['optimizer_calls']==0 and w.get('sampled_parameter_values_unchanged',w['same_parameter_values_and_versions'])
    value={'status':'PASS_SAVED_CONTEXT','id':spec['id'],'max_native_mean_reconstruction_error':error,'new_model_calls':0};write(OUT/'array_audits'/f"{spec['id']}.json",value);return value
def audit_episode(stage,seed,plan,data):
    root=OUT/'episodes'/stage/str(seed);schedule=read(CFG/'schedule.json');split=next(v for v in read(CFG/'shared_splits.json') if v['seed']==seed);initial=np.array(split['initial']);pool0=np.array(split['pool']);holdout=np.array(split['holdout']);truth=data.gbsa.to_numpy(float);ids=data.candidate_id.to_numpy(dtype=str);codes,p12,c12=representations(data.Sequence,plan['positions_1based']);contexts=0;predictions=0
    for arm in ['T','C']:
        known=initial.copy();labels=truth[known].copy();remaining=pool0.copy();queried=[];folder=root/arm;curve=pd.read_csv(folder/'discovery_curve.csv');native=pd.read_csv(folder/'native_holdout_curve.csv');assert len(curve)==5 and len(native)==6
        for batch,n in enumerate(plan['known_sizes']):
            spec=next(v for v in schedule if v['id']==f'{stage}_{seed}_{arm}_{n}');path=OUT/'actions'/spec['id'];q=np.load(path/'request_inputs.npz');assert np.array_equal(q['training_indices'],known) and np.array_equal(q['training_y'],labels) and np.array_equal(q['indices_holdout'],holdout);assert not set(known)&set(holdout)
            assert np.array_equal(q['train_X'],(p12 if arm=='T' else c12)[known]);p=np.load(path/'holdout/prediction.npz')['prediction'];values=metric(truth[holdout],p,ids[holdout]);row=native[native.known_rows==n].iloc[0];assert all(abs(values[k]-row[k])<1e-10 for k in values)
            marker=OUT/'array_audits'/f"{spec['id']}.json"
            if not marker.exists():audit_action(spec,plan)
            contexts+=1;predictions+=len(spec['predict_kinds'])
            if n==300:break
            assert np.array_equal(q['indices_pool'],remaining);scores=np.load(path/'pool/prediction.npz')['prediction'];rank=np.lexsort((ids[remaining],scores));chosen=remaining[rank[:20]];batchdir=folder/f'batch{batch+1}';commit=read(batchdir/'commit.json');returned=read(batchdir/'return.json');selection=read(batchdir/'selection.json');assert commit['indices']==returned['indices']==selection['chosen']==chosen.tolist();assert commit['candidate_ids']==ids[chosen].tolist() and commit['committed_unix']<=returned['revealed_unix'];assert returned['labels']==truth[chosen].tolist();assert len(set(chosen))==20 and not set(chosen)&set(queried) and not set(chosen)&set(holdout)
            near=(codes[chosen,None,:]!=codes[known][None,:,:]).sum(-1).min(1);assert selection['diagnostics']['nearest_real_known_hamming']==near.tolist();within=(codes[chosen,None,:]!=codes[chosen][None,:,:]).sum(-1)[np.triu_indices(20,1)];assert abs(selection['diagnostics']['within_batch_mean_hamming']-within.mean())<1e-12
            for label,part in [('first_fragment',slice(0,5)),('second_fragment',slice(5,12)),('fragment_combinations',slice(0,12))]:assert selection['diagnostics']['new_'+label]==len({tuple(v) for v in codes[chosen,part]}-{tuple(v) for v in codes[known,part]})
            known=np.r_[known,chosen];labels=np.r_[labels,np.array(returned['labels'])];queried.extend(chosen.tolist());remaining=remaining[~np.isin(remaining,chosen)];stored=np.load(batchdir/'known_after.npz');assert np.array_equal(stored['indices'],known) and np.array_equal(stored['labels'],labels)
            row=curve.iloc[batch];top=pool0[np.lexsort((ids[pool0],truth[pool0]))[:141]];expected={'discovery_regret':truth[queried].min()-truth[pool0].min(),'pool_top10_recall':len(set(queried)&set(top))/141,'cumulative_best_gbsa':truth[np.r_[initial,queried]].min()};assert all(abs(row[k]-v)<1e-10 for k,v in expected.items())
            hits=[i for i,qidx in enumerate(queried) if truth[qidx]==truth[pool0].min()];first=hits[0]//20+1 if hits else None;assert pd.isna(row.first_optimal_hit_batch) if first is None else row.first_optimal_hit_batch==first
        final=np.load(folder/'final_labels.npz');assert np.array_equal(final['indices'],known) and np.array_equal(final['labels'],labels) and len(known)==300 and len(queried)==len(set(queried))==100
    cells=pd.read_csv(root/'final_cross_evaluation_2x2.csv');assert len(cells)==4 and len(cells[['selected_by','evaluator']].drop_duplicates())==4
    for _,row in cells.iterrows():
        path=OUT/'actions'/row.action;p=np.load(path/'holdout/prediction.npz')['prediction'];values=metric(truth[holdout],p,ids[holdout]);assert all(abs(row[k]-v)<1e-10 for k,v in values.items());training=np.load(path/'request_inputs.npz');selected=np.load(root/row.selected_by/'final_labels.npz');assert np.array_equal(training['training_indices'],selected['indices']) and np.array_equal(training['training_y'],selected['labels'])
        if row.selected_by!=row.evaluator:
            spec=next(v for v in schedule if v['id']==row.action)
            if not (OUT/'array_audits'/f'{row.action}.json').exists():audit_action(spec,plan)
            contexts+=1;predictions+=1
    assert contexts==14 and predictions==24;value={'status':'PASS_COMPLETE_EPISODE','stage':stage,'seed':seed,'contexts':contexts,'predicts':predictions,'batch_returns':200,'native_holdout_points':12,'final_2x2_cells':4,'additional_model_calls':0};write(root/'independent_array_audit.json',value);return value
def audit_all(plan,schedule):
    data=pd.read_csv(ROOT/plan['data_path']);episodes=[]
    for stage,seeds in [('main',plan['seeds']),('repeat',plan['repeat_seeds'])]:
        for seed in seeds:
            marker=OUT/'episodes'/stage/str(seed)/'independent_array_audit.json';episodes.append(read(marker) if marker.exists() else audit_episode(stage,seed,plan,data))
    repeats=[]
    for seed in plan['repeat_seeds']:
        for arm in ['T','C']:
            a=OUT/'episodes/main'/str(seed)/arm;b=OUT/'episodes/repeat'/str(seed)/arm;z=np.load(a/'final_labels.npz');r=np.load(b/'final_labels.npz');assert np.array_equal(z['indices'],r['indices']) and np.array_equal(z['queried'],r['queried']) and np.array_equal(z['labels'],r['labels'])
        error=0.;count=0
        for spec in schedule:
            if spec['stage']!='repeat' or spec['seed']!=seed:continue
            main=spec['id'].replace('repeat_','main_',1)
            for name in spec['predict_kinds']:
                a=np.load(OUT/'actions'/spec['id']/name/'prediction.npz')['prediction'];b=np.load(OUT/'actions'/main/name/'prediction.npz')['prediction'];assert np.allclose(a,b,**plan['repeat_tolerance']);error=max(error,float(abs(a-b).max()));count+=1
        assert count==24;repeats.append({'seed':seed,'query_trajectories_exact':True,'predicts_compared':count,'max_absolute_prediction_difference':error,'within_frozen_tolerance':True})
    physical=[read(OUT/'actions'/s['id']/'physical_process_cost.json') for s in schedule];from .budget_contract import validate_completed
    validate_completed(read(CFG/'expected_completion.json'),read(OUT/'call_ledger.json'),physical);assert abs(sum(p['full_process_wall_seconds'] for p in physical)-read(OUT/'call_ledger.json')['GPU_seconds'])<1e-6
    ordered=sorted(physical,key=lambda v:v['started_unix']);assert all(a['finished_unix']<=b['started_unix'] for a,b in zip(ordered,ordered[1:]))
    write(OUT/'independent_repeats.json',{'status':'PASS_THREE_FULL_PAIRED_REPEATS','seeds':repeats,'additional_model_calls':0});write(OUT/'independent_array_audit.json',{'status':'PASS_COMPLETE_SAVED_ARRAYS','episodes':len(episodes),'effective_contexts':len(schedule),'complete_main_seeds':30,'complete_repeat_seeds':3,'new_model_calls':0});return physical
