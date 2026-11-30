"""Local independent reconstruction from saved arrays; no model imports or calls."""
from pathlib import Path
import argparse,json,time,math,psutil
import numpy as np
import pandas as pd
from scipy.stats import rankdata,pearsonr
ROOT=Path(__file__).resolve().parents[1]

def read(p):return json.loads(p.read_text(encoding='utf-8'))
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def ordered(values,ids):return np.array(sorted(range(len(values)),key=lambda i:(float(values[i]),str(ids[i]))))
def seed32(*parts):return int(np.random.SeedSequence([20261028,*parts]).generate_state(1,dtype=np.uint32)[0])

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--records',required=True);ap.add_argument('--output',required=True);a=ap.parse_args()
    base=Path(a.records);dest=Path(a.output);dest.mkdir(parents=True,exist_ok=False);started=time.time();cpu_start=time.process_time()
    p=read(ROOT/'configs/experiments/bo_pool_kb_fixed_20261028/frozen_plan.json');frame=pd.read_csv(ROOT/p['data_path'])
    y=frame.gbsa.to_numpy(float);ids=frame.candidate_id.to_numpy(dtype=str);X=np.load(base/'canonical_inputs.npz')['X']
    records=[];phases=0;updates=0;exposures=0;val=0;temporary=0;returned_count=0
    for seed in p['seeds']:
        sf=base/'seeds'/str(seed);split=read(sf/'split.json');per=np.random.default_rng(seed32(seed,1)).permutation(2004)
        assert split['holdout']==per[:401].tolist() and split['initial']==per[401:601].tolist() and split['P0']==per[601:].tolist()
        h=np.array(split['holdout']);initial=np.array(split['initial']);p0=np.array(split['P0']);top=set(p0[ordered(y[p0],ids[p0])[:math.ceil(.1*len(p0))]])
        for arm in p['arms']:
            known=initial.copy();remaining=p0.copy();queries=[]
            for batch in range(1,6):
                folder=sf/arm/f'batch{batch}';q=read(folder/'query_and_reveal.json');selected=np.array(q['chosen'])
                assert q['known_before']==known.tolist() and len(set(selected))==20 and set(selected)<=set(remaining) and not set(selected)&set(h)
                assert np.array_equal(q['returned_truth'],y[selected]) and not q['pseudo_retained_for_training']
                if arm=='R':assert np.array_equal(selected,np.random.default_rng(seed32(seed,3,batch)).choice(remaining,20,replace=False))
                elif arm=='T':
                    z=np.load(folder/'selection_prediction/predictions.npz');pred=z['raw_views'].mean(0)
                    assert np.allclose(pred,z['prediction'],atol=1e-6,rtol=1e-6)
                    assert np.array_equal(selected,remaining[ordered(pred,ids[remaining])[:20]])
                else:
                    pool=remaining.copy();pseudo=[]
                    for j in range(20 if arm=='K' else 1):
                        source=sf/'shared_initial_pool' if batch==1 and j==0 else folder/f'prediction{j}'
                        members=np.load(source/'predictions.npz')['members'];assert members.shape==(5,len(pool))
                        if arm=='E':score=members.mean(0)
                        else:
                            sorted_members=np.sort(members,axis=0);score=sorted_members[0]+.4*(sorted_members[1]-sorted_members[0])
                        ordered_ids=pool[ordered(score,ids[pool])]
                        if arm!='K':assert np.array_equal(selected,ordered_ids[:20])
                        else:
                            assert selected[j]==ordered_ids[0];idx=int(np.where(pool==selected[j])[0][0]);pseudo.append(float(members[:,idx].mean()));pool=pool[pool!=selected[j]]
                            if j<19:
                                temp=folder/f'KB_fit{j+1:02d}';z=np.load(temp/'training_inputs.npz');c=read(temp/'training_contract.json');rule=read(folder/'batch_training_rule.json')
                                assert c['role']=='fixed_epoch' and c['epoch_source']==rule['epoch_source'] and c['inherited_epochs']==rule['epochs']
                                assert not c['validation_performed'] and c['validation_forwards']==0 and c['pseudo_rows']==j+1
                                assert np.array_equal(z['pseudo_y'],pseudo) and np.array_equal(z['pseudo_X'],X[selected[:j+1]])
                                assert np.array_equal(z['real_indices'],known) and np.array_equal(z['real_y'],y[known])
                                scale=[float(y[known].mean()),float(y[known].std()) or 1.]
                                assert np.allclose(scale,c['fixed_scale_real_D_only'],atol=1e-12,rtol=1e-12)
                                source=base/Path(c['epoch_source']).relative_to('reports/bo_pool_kb_fixed_20261028')
                                assert read(source/'training_contract.json')['real_indices']==known.tolist()
                                for m,e in enumerate(c['inherited_epochs']):
                                    member=read(temp/f'member{m}.json');teacher=read(source/f'member{m}.json');r=member['fixed_epoch'];n=len(known)+j+1
                                    assert member['inherited_epoch']==teacher['selected_epoch']==e and member['validation_MSE'] is None and r['validation_forwards']==0
                                    assert member['initial_seed']==teacher['initial_seed']==seed32(seed,10,m)
                                    orders=np.load(temp/f'member{m}_fixed_schedule.npz')['orders'];rng=np.random.default_rng(seed32(seed,12,m))
                                    assert orders.shape==(e,n)
                                    for row in orders:assert np.array_equal(row,rng.permutation(n))
                                    assert r['updates']==e*math.ceil(n/64) and r['sequence_exposures']==e*n
                                temporary+=1
                    if arm=='K':
                        assert np.array_equal(q['pseudo_values_discarded'],pseudo)
                        commit=read(folder/'batch_selection.json');assert commit['chosen']==q['chosen'] and commit['committed_unix']<=q['revealed_unix']
                queries.extend(selected);known=np.r_[known,selected];remaining=remaining[~np.isin(remaining,selected)];returned_count+=20
                m=read(folder/'metrics.json');regret=float(y[queries].min()-y[p0].min());recall=len(set(queries)&top)/len(top)
                assert abs(m['discovery_regret']-regret)<1e-10 and abs(m['pool_top10_recall']-recall)<1e-12 and abs(m['cumulative_best_gbsa']-float(y[np.r_[initial,queries]].min()))<1e-10
            assert len(set(queries))==100 and len(known)==300
            z=np.load(sf/arm/'final_holdout/evaluation.npz');pred=np.load(sf/arm/'final_holdout/predictions.npz')
            assert np.array_equal(z['known'],known) and np.array_equal(z['truth'],y[h]) and np.array_equal(z['indices'],h)
            assert pred['raw_views'].shape==(8,401) and np.allclose(pred['raw_views'].mean(0),pred['prediction'],atol=1e-6,rtol=1e-6)
            pp=pred['prediction'];k=math.ceil(.1*len(h));aids=ordered(y[h],ids[h]);bids=ordered(pp,ids[h])
            metrics={'spearman':0. if np.ptp(pp)==0 else float(pearsonr(rankdata(y[h]),rankdata(pp))[0]),'top10_recall':len(set(aids[:k])&set(bids[:k]))/k,
              'best10_regret':float(y[h][bids[:10]].min()-y[h].min()),'mae':float(abs(y[h]-pp).mean()),'rmse':float(np.sqrt(((y[h]-pp)**2).mean()))}
            actual=read(sf/arm/'final.json');assert all(abs(metrics[key]-actual['holdout'][key])<1e-10 for key in metrics)
            context_rel=Path(actual['final_context_path'])
            original=ROOT/'evidence/bo_pool_refresh_20261028/remote_archive_delivery_20261028/reports/bo_pool_refresh_20261028'
            context=base/context_rel.relative_to('reports/bo_pool_kb_fixed_20261028') if arm=='K' else original/context_rel.relative_to('reports/bo_pool_refresh_20261028')
            ct=np.load(context/'training.npz');assert np.array_equal(ct['known'],known) and np.array_equal(ct['y'],y[known]) and np.array_equal(ct['X'],X[known])
            scaled_y=y[known].astype(np.float32).astype(float)
            assert np.allclose(ct['mean'],scaled_y.mean(),atol=1e-12,rtol=1e-12) and np.allclose(ct['scale'],scaled_y.std() or 1.,atol=1e-12,rtol=1e-12)
            records.append({'seed':seed,'arm':arm,'discovery_regret':regret,'pool_top10_recall':recall,**{'holdout_'+key:value for key,value in metrics.items()}})
        for b in range(1,6):
            fit=sf/'K'/f'batch{b}/returned_fit';c=read(fit/'training_contract.json');z=np.load(fit/'training_inputs.npz');n=len(z['real_y'])
            perm=np.random.default_rng(seed32(seed,2)).permutation(n);v=perm[:math.ceil(.2*n)];f=perm[len(v):]
            assert c['validation_positions']==v.tolist() and c['fitting_positions']==f.tolist() and len(z['pseudo_y'])==0
            assert np.allclose(c['selection_scale_real_F_only'],[z['real_y'][f].mean(),z['real_y'][f].std() or 1.],atol=1e-12,rtol=1e-12)
            assert np.allclose(c['final_scale_real_known_only'],[z['real_y'].mean(),z['real_y'].std() or 1.],atol=1e-12,rtol=1e-12)
            for m in range(5):
                r=read(fit/f'member{m}.json');assert r['selected_epoch']==int(np.argmin(r['validation_MSE']))+1 and r['refit']['epochs']==r['selected_epoch']
                for phase,stream in [('selection',11),('refit',12)]:
                    orders=np.load(fit/f'member{m}_{phase}_schedule.npz')['orders'];rng=np.random.default_rng(seed32(seed,stream,m));row=r[phase]
                    for order in orders:assert np.array_equal(order,rng.permutation(row['training_rows']))
                    assert row['updates']==row['epochs']*math.ceil(row['training_rows']/64) and row['sequence_exposures']==row['epochs']*row['training_rows']
        # New K training counters independently reconciled to member records.
        for f in (sf/'K').rglob('member*.json'):
            m=read(f)
            for phase in ['selection','refit','fixed_epoch']:
                if phase not in m:continue
                r=m[phase];phases+=1;updates+=r['updates'];exposures+=r['sequence_exposures'];val+=r['validation_forwards']
    df=pd.DataFrame(records);df.to_csv(dest/'independent_final_metrics.csv',index=False);assert len(df)==150 and returned_count==15000 and temporary==2850 and phases==15750
    orig=pd.read_csv(base/'final_metrics.csv');joined=df.merge(orig,on=['seed','arm'],suffixes=('_independent','_report'),validate='one_to_one')
    cols=[c for c in df if c not in ['seed','arm']];errors={c:float(np.max(abs(joined[c+'_independent']-joined[c+'_report']))) for c in cols};assert max(errors.values())<1e-10
    ledger=read(base/'call_ledger.json');new=ledger['new_counts'];assert new['member_fits_attempted']==phases and new['optimizer_updates']==updates and new['new_backward_calls']==updates and new['training_forwards']==updates and new['sequence_exposures']==exposures and new['validation_forwards']==val
    draws=np.random.default_rng(p['bootstrap_seed']).integers(0,30,size=(10000,30));assert np.array_equal(draws,np.load(base/'bootstrap_draws.npy'))
    wide=df.pivot(index='seed',columns='arm',values='discovery_regret').sort_index();pairs=[]
    published=pd.read_csv(base/'paired_comparisons.csv')
    for candidate,baseline in [('K','E'),('K','T'),('L','E'),('K','L'),('T','R')]:
        delta=(wide[baseline]-wide[candidate]).to_numpy();boot=delta[draws].mean(1);ci=np.percentile(boot,[1.25,98.75]);pub=published[(published.candidate==candidate)&(published.baseline==baseline)].iloc[0]
        assert abs(delta.mean()-pub.mean_benefit)<1e-12 and np.allclose(ci,[pub.CI_low,pub.CI_high],atol=1e-12,rtol=1e-12)
        assert abs(float(np.median(delta))-pub.median_benefit)<1e-12
        assert (int((delta>1e-12).sum()),int((abs(delta)<=1e-12).sum()),int((delta< -1e-12).sum()))==(pub.wins,pub.ties,pub.losses)
        positive=np.sort(delta[delta>0])[::-1]
        for key,value in [('largest6_positive_share_of_positive_sum',float(positive[:6].sum()/positive.sum()) if positive.sum()>0 else None),('largest6_positive_share_of_net_sum',float(positive[:6].sum()/delta.sum()) if delta.sum()>0 else None)]:
            assert pd.isna(pub[key]) if value is None else abs(value-pub[key])<1e-12
        pairs.append({'candidate':candidate,'baseline':baseline,'mean':float(delta.mean()),'CI_low':float(ci[0]),'CI_high':float(ci[1])})
    pd.DataFrame(pairs).to_csv(dest/'independent_paired.csv',index=False)
    costs=pd.read_csv(base/'physical_actions.csv');phase=pd.read_csv(base/'member_training_phases.csv');stand=pd.read_csv(base/'standalone_cost_per_seed.csv')
    assert not costs.duplicated(['execution_phase','path']).any() and len(phase)==49050 and len(stand)==150
    for execution in ['original','replacement']:
        c=p['inherited_counts'] if execution=='original' else new
        ac=costs[costs.execution_phase==execution];ph=phase[phase.execution_phase==execution]
        assert int(ph.optimizer_updates.sum())==c['optimizer_updates'] and int(ph.sequence_exposures.sum())==c['sequence_exposures']
        assert int(ph.validation_forwards.sum())==c['validation_forwards'] and len(ph)==c['member_fits_attempted']
    assert int((phase[phase.role!='superseded_old_K'].phase=='fixed_epoch').sum())==14250
    for row in stand.itertuples():assert abs(row.resident_standalone_seconds-row.arm_interval_seconds-row.shared_initial_fit_and_pool_seconds)<1e-10
    cost_audit=read(base/'cost_accounting_audit.json');stage=read(base/'model_stage_cost.json')
    assert abs(cost_audit['cumulative_GPU_process_seconds']-p['inherited_GPU_seconds']-stage['wall_seconds'])<1e-9 and cost_audit['cumulative_GPU_process_seconds']<=86400
    assert stand.cold_full_process_seconds.isna().all() and stand.CPU_full_lifecycle_seconds.isna().all()
    decision=read(base/'stage_decision.json');assert decision['science_matrix_complete'] and not decision['complete_cold_cost_measured']
    tops=df.pivot(index='seed',columns='arm',values='pool_top10_recall');scores=df.pivot(index='seed',columns='arm',values='holdout_spearman')
    pp=pd.DataFrame(pairs);main=pp[(pp.candidate=='K')&pp.baseline.isin(['E','T'])];expected=bool((main['mean']>=.5).all() and (main.CI_low>0).all() and (tops['K']-tops['T']).mean()>=-.02 and (scores['K']-scores['T']).mean()>=-.01)
    assert decision['scientific_further_validation_criterion_met']==expected
    assert abs(decision['pool_recall_K_minus_T']-float((tops['K']-tops['T']).mean()))<1e-12 and abs(decision['common_holdout_spearman_K_minus_T']-float((scores['K']-scores['T']).mean()))<1e-12
    write(dest/'independent_review.json',{'status':'PASS_COMPLETE_SAVED_RECORD_RECONSTRUCTION','seeds':30,'batch_outputs':750,'final_outputs':150,'virtual_returns':returned_count,
      'KB_fixed_updates':temporary,'new_member_phases':phases,'new_optimizer_updates':updates,'new_sequence_exposures':exposures,'new_validation_forwards':val,
      'maximum_metric_absolute_errors':errors,'paired_bootstrap_reproduced':True,'cost_closure_reproduced':True,'missing_measurements_preserved':True,
      'model_imports_and_calls':0,'wall_seconds':time.time()-started,'CPU_component_seconds':time.process_time()-cpu_start,'full_local_review_process_CPU_seconds':sum(psutil.Process().cpu_times()[:2]),'peak_RSS_GiB':getattr(psutil.Process().memory_info(),'peak_wset',None)/2**30 if getattr(psutil.Process().memory_info(),'peak_wset',None) is not None else None,'cost_scope_unresolved':True})
    print(json.dumps(read(dest/'independent_review.json')))
if __name__=='__main__':main()
