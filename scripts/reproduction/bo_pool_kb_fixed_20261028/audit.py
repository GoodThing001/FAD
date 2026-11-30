"""Independent saved-array reconstruction of selections, returns, fits and metrics."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import rankdata,pearsonr
from .common import ROOT,OUT,CFG,ARMS,OLD,read,write,split,seed32

def ordering(values,ids):return sorted(range(len(values)),key=lambda i:(float(values[i]),str(ids[i])))

def metrics(y,p,ids):
    k=int(np.ceil(len(y)*.1));a=ordering(y,ids);b=ordering(p,ids)
    return {'spearman':0. if np.ptp(p)==0 else float(pearsonr(rankdata(y),rankdata(p))[0]),
      'top10_recall':len(set(a[:k])&set(b[:k]))/k,'best10_regret':float(min(y[b[:10]])-min(y)),
      'mae':float(np.mean(abs(y-p))),'rmse':float(np.sqrt(np.mean((y-p)**2)))}

def validate_schedule(contract,member,phase,row,shuffle_seed):
    z=np.load(contract.with_name(f'member{member}_{phase}_schedule.npz'));orders=z['orders'];n=row['training_rows']
    assert orders.shape==(row['epochs'],n) and int(z['batch_size'])==64
    rng=np.random.default_rng(shuffle_seed)
    for actual in orders:assert np.array_equal(actual,rng.permutation(n))
    assert row['updates']==row['training_forwards']==row['epochs']*int(np.ceil(n/64))
    assert row['sequence_exposures']==row['epochs']*n and row['last_batch_size']==(n%64 or 64)


def seed_audit(seed,frame):
    folder=OUT/'seeds'/str(seed);initial,p0,h=split(len(frame),seed)
    ids=frame.candidate_id.to_numpy(dtype=str);truth=frame.gbsa.to_numpy(float)
    saved=read(folder/'split.json');assert saved['initial']==initial.tolist() and saved['P0']==p0.tolist() and saved['holdout']==h.tolist()
    counter={'query_returns':0,'holdout_predictions':0,'saved_member_fits':0,'KB_updates':0,'saved_candidate_predictions':0}
    for arm in ARMS:
        known=initial.copy();remaining=p0.copy();queried=[]
        for batch in range(1,6):
            path=folder/arm/f'batch{batch}';q=read(path/'query_and_reveal.json');chosen=np.array(q['chosen'])
            assert q['known_before']==known.tolist() and len(set(chosen))==20 and set(chosen)<=set(remaining)
            assert not set(chosen)&set(h) and np.array_equal(q['returned_truth'],truth[chosen])
            assert q['reveal_after_complete_batch'] and not q['pseudo_retained_for_training']
            if arm=='R':
                expected=np.random.default_rng(seed32(seed,3,batch)).choice(remaining,20,replace=False)
                assert np.array_equal(chosen,expected)
            elif arm=='T':
                p=np.load(path/'selection_prediction/predictions.npz');prediction=p['prediction'];raw=p['raw_views']
                assert raw.shape==(8,len(remaining)) and np.allclose(raw.mean(0),prediction,atol=1e-6,rtol=1e-6)
                assert np.array_equal(chosen,remaining[ordering(prediction,ids[remaining])[:20]])
                assert np.array_equal(np.load(path/'selection_prediction/query_indices.npy'),remaining)
            else:
                pool=remaining.copy();pseudo=[]
                for step in range(20 if arm=='K' else 1):
                    source=folder/'shared_initial_pool' if batch==1 and step==0 else path/f'prediction{step}'
                    members=np.load(source/'predictions.npz')['members'];assert members.shape==(5,len(pool)) and np.isfinite(members).all()
                    if source.name!='shared_initial_pool':assert np.array_equal(np.load(source/'query_indices.npy'),pool)
                    score=members.mean(0) if arm=='E' else np.quantile(members,.1,axis=0,method='linear')
                    if arm!='K':assert np.array_equal(chosen,pool[ordering(score,ids[pool])[:20]])
                    else:
                        i=ordering(score,ids[pool])[0];assert chosen[step]==pool[i];pseudo.append(float(members[:,i].mean()))
                        pool=pool[pool!=chosen[step]]
                        if step<19:
                            fit_path=path/f'KB_fit{step+1:02d}';z=np.load(fit_path/'training_inputs.npz')
                            assert np.array_equal(z['real_indices'],known) and np.array_equal(z['real_y'],truth[known])
                            assert np.allclose(z['pseudo_y'],pseudo,atol=0,rtol=0)
                            assert np.array_equal(z['pseudo_X'],np.load(OUT/'canonical_inputs.npz')['X'][chosen[:step+1]])
                            counter['KB_updates']+=1
                    counter['saved_candidate_predictions']+=1
                if arm=='K':assert np.array_equal(q['pseudo_values_discarded'],pseudo)
            queried.extend(chosen);known=np.r_[known,chosen];remaining=remaining[~np.isin(remaining,chosen)]
            assert q['known_after']==known.tolist()
            m=read(path/'metrics.json');regret=float(truth[queried].min()-truth[p0].min())
            top=set(p0[ordering(truth[p0],ids[p0])[:int(np.ceil(len(p0)*.1))]])
            assert abs(m['discovery_regret']-regret)<1e-10 and abs(m['pool_top10_recall']-len(set(queried)&top)/len(top))<1e-12
            assert (path/'COMPLETE.json').exists();counter['query_returns']+=20
            if arm in ['E','L','K']:
                z=np.load(path/'returned_fit/training_inputs.npz')
                assert np.array_equal(z['real_indices'],known) and np.array_equal(z['real_y'],truth[known]) and len(z['pseudo_y'])==0
            elif arm=='T':assert np.array_equal(np.load(path/'returned_context/training.npz')['known'],known)
        assert len(set(queried))==100 and len(known)==300
        z=np.load(folder/arm/'final_holdout/evaluation.npz');p=np.load(folder/arm/'final_holdout/predictions.npz')
        assert np.array_equal(z['indices'],h) and np.array_equal(z['truth'],truth[h]) and np.array_equal(z['known'],known)
        assert np.allclose(p['raw_views'].mean(0),p['prediction'],atol=1e-6,rtol=1e-6)
        expected=metrics(truth[h],p['prediction'],ids[h]);actual=read(folder/arm/'final.json')
        assert all(abs(expected[k]-actual['holdout'][k])<1e-10 for k in expected)
        context_path=ROOT/actual['final_context_path']/'training.npz'
        if not context_path.exists() and arm!='K':context_path=OLD/Path(actual['final_context_path']).relative_to('reports/bo_pool_refresh_20261028')/'training.npz'
        training=np.load(context_path)
        assert np.array_equal(training['known'],known) and np.array_equal(training['y'],truth[known])
        counter['holdout_predictions']+=1
    counter['real_training_phases']=0;counter['fixed_training_phases']=0
    for contract in folder.rglob('training_contract.json'):
        z=np.load(contract.with_name('training_inputs.npz'));c=read(contract)
        assert not set(z['real_indices'])&set(h)
        assert np.array_equal(z['real_y'],truth[z['real_indices']])
        fixed=c.get('role')=='fixed_epoch'
        if fixed:
            source=ROOT/c['epoch_source'];teacher=read(source/'training_contract.json')
            assert c['real_indices']==teacher['real_indices'] and not c['validation_performed'] and c['validation_forwards']==0
            expected_scale=[float(z['real_y'].mean()),float(z['real_y'].std()) or 1.]
            assert np.allclose(c['fixed_scale_real_D_only'],expected_scale,atol=1e-12,rtol=1e-12)
            for member in range(5):
                m=read(contract.with_name(f'member{member}.json'));t=read(source/f'member{member}.json')
                assert m['initial_seed']==t['initial_seed']==seed32(seed,10,member)
                assert m['inherited_epoch']==t['selected_epoch']==c['inherited_epochs'][member]
                assert m['validation_MSE'] is None and m['fixed_epoch']['validation_forwards']==0
                validate_schedule(contract,member,'fixed',m['fixed_epoch'],seed32(seed,12,member))
                counter['fixed_training_phases']+=1;counter['saved_member_fits']+=1
        else:
            assert len(z['pseudo_y'])==0
            f=np.array(c['fitting_positions']);v=np.array(c['validation_positions'])
            assert len(v)==int(np.ceil(.2*len(z['real_y']))) and not set(f)&set(v) and set(f)|set(v)==set(range(len(z['real_y'])))
            for name,y in [('selection_scale_real_F_only',z['real_y'][f]),('final_scale_real_known_only',z['real_y'])]:
                assert np.allclose(c[name],[float(y.mean()),float(y.std()) or 1.],atol=1e-12,rtol=1e-12)
            for member in range(5):
                m=read(contract.with_name(f'member{member}.json'));trace=m['validation_MSE']
                assert len(trace)<=100 and m['selected_epoch']==int(np.argmin(trace))+1 and m['refit']['epochs']==m['selected_epoch']
                assert m['initial_seed']==seed32(seed,10,member)
                for phase,part in [('selection',11),('refit',12)]:
                    if contract.with_name(f'member{member}_{phase}_schedule.npz').exists():
                        validate_schedule(contract,member,phase,m[phase],seed32(seed,part,member))
                counter['real_training_phases']+=2;counter['saved_member_fits']+=2
    for batch in range(1,6):
        path=folder/'K'/f'batch{batch}';rule=read(path/'batch_training_rule.json');commit=read(path/'batch_selection.json');returned=read(path/'query_and_reveal.json')
        assert commit['chosen']==returned['chosen'] and commit['committed_unix']<=returned['revealed_unix']
        assert rule['known_before']==returned['known_before'] and not rule['temporary_validation_allowed']
        for step in range(1,20):
            c=read(path/f'KB_fit{step:02d}/training_contract.json')
            assert c['epoch_source']==rule['epoch_source'] and c['inherited_epochs']==rule['epochs']
            assert c['fixed_scale_real_D_only']==rule['scale_from_real_D'] and c['pseudo_rows']==step
    assert counter['real_training_phases']==160 and counter['fixed_training_phases']==475
    assert counter['saved_member_fits']==635 and counter['KB_updates']==95
    result={'status':'PASS_SAVED_SEED_ARRAYS','seed':seed,'additional_model_calls':0,**counter}
    write(folder/'independent_array_audit.json',result);return result

def audit_all():
    p=read(CFG/'frozen_plan.json');frame=pd.read_csv(ROOT/p['data_path']);done=[]
    for seed in p['seeds']:
        if not (OUT/'seeds'/str(seed)/'COMPLETE.json').exists():continue
        path=OUT/'seeds'/str(seed)/'independent_array_audit.json'
        done.append(read(path) if path.exists() else seed_audit(seed,frame))
    complete=len(done)==30
    write(OUT/'independent_array_audit.json',{'status':'PASS_COMPLETE_SAVED_ARRAYS' if complete else 'PARTIAL_SAVED_ARRAYS_ONLY',
      'seeds':len(done),'query_returns':sum(x['query_returns'] for x in done),'holdout_predictions':sum(x['holdout_predictions'] for x in done),
      'additional_model_calls':0,'complete_matrix':complete})
    return complete
