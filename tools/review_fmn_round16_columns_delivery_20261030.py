"""Independent CPU-only reconstruction of the saved 3080 column results."""
import os
os.environ['OMP_NUM_THREADS']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
import argparse
import io
import json
import sqlite3
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.model_selection import train_test_split, GroupShuffleSplit

TAG='rna_round16_columns_3080_recovery1_20261028'
KEYS=['spearman','top10_recall','best10_regret','mae','rmse']
UNITS=['T0']+[f'ADD_{j:04d}' for j in range(4946)]+[f'DROP_P_{j:02d}' for j in range(48)]


def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def measures(y,p,indices):
    r=rankdata(p,axis=1);r-=r.mean(axis=1,keepdims=True)
    ry=rankdata(y);ry-=ry.mean()
    denominator=np.sqrt(np.sum(r*r,axis=1)*np.sum(ry*ry))
    rho=np.divide(np.sum(r*ry,axis=1),denominator,out=np.zeros(len(p)),where=denominator>0)
    order=np.lexsort((np.broadcast_to(indices,p.shape),np.round(p,12)),axis=1)
    k=int(np.ceil(len(y)/10));truth_order=np.lexsort((indices,np.round(y,12)))
    top=np.zeros(len(y),dtype=bool);top[truth_order[:k]]=True
    error=p-y
    return np.column_stack([rho,top[order[:,:k]].sum(axis=1)/k,
        y[order[:,:10]].min(axis=1)-y.min(),np.abs(error).mean(axis=1),np.sqrt((error**2).mean(axis=1))])


def check_numeric(left,right,tolerance=1e-10):
    left=np.asarray(left,float);right=np.asarray(right,float)
    assert np.allclose(left,right,atol=tolerance,rtol=tolerance,equal_nan=True), 'saved_numeric_record_mismatch'
    mask=np.isfinite(left)&np.isfinite(right)
    return float(np.max(np.abs(left[mask]-right[mask]))) if mask.any() else None


def run(root,out):
    started=time.perf_counter();cpu=time.process_time();folder=root/'reports'/TAG
    assert not (out/'COMPLETE.json').exists() and not (out/'FAILED.json').exists()
    active=json.loads((root/'data/active_dataset.json').read_text(encoding='utf-8'))
    assert active['dataset_id']=='fad_latest_20261021'
    registry=pd.read_csv(root/'data/registry.csv')
    assert active['sha256'].upper()==registry.loc[registry.dataset_id==active['dataset_id'],'sha256'].iloc[0].upper()
    frame=pd.read_csv(root/active['path']);assert len(frame)==2004 and frame.candidate_id.is_unique and frame.Sequence.str.len().eq(149).all()
    plan=json.loads((root/'configs/experiments'/TAG/'plan.json').read_text(encoding='utf-8'))
    z=np.load(root/plan['feature_cache']);P=z['P'];extra=z['extra'];ids=z['feature_ids'].tolist()
    positions=[115,116,117,118,119,133,134,135,136,137,138,139]
    codes=np.array([['ACGU'.index(s[i-1]) for i in positions] for s in frame.Sequence],dtype=np.int8)
    assert np.array_equal(codes,z['codes']) and np.array_equal(P,np.eye(4,dtype=np.float32)[codes].reshape(2004,48))
    assert frame.candidate_id.tolist()==z['candidate_id'].tolist() and len(ids)==4946
    shared=json.loads((folder/'shared_splits.json').read_text(encoding='utf-8'))
    seeds=list(range(171001,171031))+list(range(173001,173031))
    assert set(shared)==set(map(str,seeds))
    arrays=[];cost_rows=[];seed_reviews=[];distance_summary=[];max_raw_mean_error=0.;total_measured=0;total_inherited=0
    groups=frame.Sequence.str[114:119].to_numpy();indices=np.arange(2004)
    for seed in seeds:
        sd=folder/'background/seeds'/str(seed);split=json.loads((sd/'split.json').read_text(encoding='utf-8'))
        phase='random' if seed<173000 else 'group'
        if phase=='random':tr,te=train_test_split(indices,test_size=.2,random_state=seed)
        else:tr,te=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=seed).split(indices,groups=groups))
        assert np.array_equal(tr,split['train']) and np.array_equal(te,split['test'])
        assert shared[str(seed)]=={k:split[k] for k in ['seed','phase','train','test']}
        if phase=='group':assert not set(groups[tr])&set(groups[te])
        y=frame.gbsa.to_numpy(float)[te]
        assert np.array_equal(y,split['truth']) and frame.candidate_id.iloc[te].tolist()==split['candidate_id']
        distance=np.min(np.sum(codes[te,None,:]!=codes[tr][None,:,:],axis=2),axis=1)
        assert np.array_equal(distance,split['min_train_hamming'])
        assert json.loads((sd/'COMPLETE.json').read_text(encoding='utf-8'))['units']==4995
        assert json.loads((sd/'array_audit.json').read_text(encoding='utf-8'))['status']=='PASS_SAVED_ARRAYS'
        pred=np.empty((4995,len(te)));stored=np.empty((4995,5));records=[]
        active_P=np.ptp(P[tr],axis=0)!=0;active_extra=np.ptp(extra[tr],axis=0)!=0
        db=sqlite3.connect(sd/'predictions.sqlite');db.execute('PRAGMA query_only=ON')
        assert db.execute('SELECT count(*) FROM units').fetchone()[0]==4995
        rows={row[0]:row[1:] for row in db.execute('SELECT * FROM units')}
        assert set(rows)==set(UNITS)
        for index,unit in enumerate(UNITS):
            kind,feature,state,blob,metric,cost,identifiable=rows[unit]
            expected_kind='baseline' if index==0 else ('add' if index<=4946 else 'drop')
            expected_feature='' if index==0 else (ids[index-1] if index<=4946 else str(index-4947))
            assert kind==expected_kind and feature==expected_feature
            identifiable=bool(identifiable)
            expected_identifiable=True if index==0 else bool(active_extra[index-1] if index<=4946 else active_P[index-4947])
            assert identifiable==expected_identifiable
            assert state==('COMPLETE' if identifiable else 'INHERITED_IDENTICAL_PIPELINE')
            with np.load(io.BytesIO(blob)) as values:
                p=values['prediction'];raw=values['raw_views']
                assert p.shape==(len(te),) and raw.shape==(8,len(te)) and np.isfinite(p).all() and np.isfinite(raw).all()
                mean=raw.mean(axis=0)
                assert np.allclose(mean,p,atol=1e-6,rtol=1e-6)
                max_raw_mean_error=max(max_raw_mean_error,float(np.max(abs(mean-p))))
                pred[index]=p
            if not identifiable:assert np.array_equal(pred[index],pred[0])
            metric=json.loads(metric);stored[index]=[metric[k] for k in KEYS]
            cost=json.loads(cost)
            if identifiable:
                assert cost['views']==8 and all(np.isfinite(cost[k]) and cost[k]>=0 for k in ['context_seconds','predict_seconds','total_seconds','CPU_seconds','CUDA_predict_ms'])
                assert cost['peak_torch_allocated_GiB']<=4 and cost['peak_torch_reserved_GiB']<=4
                total_measured+=1
            else:
                assert cost['views']==0 and all(cost[k] is None for k in ['context_seconds','predict_seconds','total_seconds'])
                total_inherited+=1
            records.append(dict(seed=seed,phase=phase,unit=unit,kind=kind,feature=feature,identifiable=identifiable,state=state))
            cost_rows.append(dict(seed=seed,phase=phase,unit=unit,state=state,**cost))
        db.close()
        calculated=measures(y,pred,te);max_error=check_numeric(calculated,stored)
        part=pd.DataFrame(records)
        for j,k in enumerate(KEYS):part[k]=calculated[:,j]
        arrays.append(part)
        recorded_distance=pd.read_csv(sd/'distance_metrics.csv',keep_default_na=False).set_index(['unit','distance'])
        for d in sorted(set(distance)):
            mask=distance==d;n=int(mask.sum());values=measures(y[mask],pred[:,mask],te[mask]) if n>=20 else None
            saved=recorded_distance.loc[[(unit,int(d)) for unit in UNITS]]
            assert np.all(saved.n.to_numpy(int)==n)
            if values is not None:
                check_numeric(values,saved[KEYS].to_numpy(float))
                distance_summary.append(dict(seed=seed,phase=phase,distance=int(d),n=n,**dict(zip(KEYS,values[0]))))
            else:
                assert (saved.status=='TOO_FEW_QUERY_ROWS').all()
                distance_summary.append(dict(seed=seed,phase=phase,distance=int(d),n=n,status='TOO_FEW_QUERY_ROWS'))
        review=dict(seed=seed,phase=phase,train=len(tr),test=len(te),outputs=4995,saved_metric_max_error=max_error,status='PASS_SAVED_ARRAY_RECOMPUTATION',model_calls=0)
        seed_reviews.append(review);save(out/'seeds'/f'{seed}.json',review)
        print(json.dumps(review),flush=True)
    allrows=pd.concat(arrays,ignore_index=True)
    saved=pd.read_csv(folder/'all_columns_per_seed.csv').set_index(['seed','unit']).sort_index()
    actual=allrows.set_index(['seed','unit']).sort_index()
    assert actual.index.equals(saved.index);check_numeric(actual[KEYS],saved[KEYS])
    expectations=pd.read_csv(root/'configs/experiments'/TAG/'reuse_expectations.csv').set_index(['seed','unit']).sort_index()
    assert len(expectations)==95451
    check_numeric(actual.loc[expectations.index,KEYS],expectations[KEYS])
    allrows.to_csv(out/'recomputed_per_seed_metrics.csv',index=False)
    cost=pd.DataFrame(cost_rows);cost.to_csv(out/'recovered_physical_unit_costs.csv',index=False)
    pd.DataFrame(distance_summary).to_csv(out/'baseline_distance_metrics.csv',index=False)
    summary=json.loads((folder/'stage_decision.json').read_text(encoding='utf-8'))
    assert summary['outputs']==len(allrows)==299700 and not summary['original_full_round_complete']
    ledger=json.loads((folder/'cumulative_call_ledger.json').read_text(encoding='utf-8'))['counters']
    assert ledger['predicts_completed']==total_measured and ledger['inherited']==total_inherited
    assert total_measured+total_inherited==299700 and ledger['predicts_attempted']-total_measured==2
    assert ledger['contexts_attempted']==ledger['predicts_attempted']<=299700 and ledger['views_charged']==ledger['predicts_attempted']*8<=2397600
    rng=np.random.default_rng(202610273080);draws=rng.integers(0,30,(20000,30));summary_rows=[]
    paired_saved=pd.read_csv(folder/'paired_column_summary.csv').set_index(['phase','unit'])
    phase_results={}
    for phase in ['random','group']:
        part=allrows[allrows.phase==phase];base=part[part.unit=='T0'].set_index('seed').sort_index();names=sorted(set(part.unit)-{'T0'})
        gains=part.pivot(index='seed',columns='unit',values='spearman')[names].sort_index().to_numpy()-base.spearman.to_numpy()[:,None]
        ident=part.pivot(index='seed',columns='unit',values='identifiable')[names].sort_index().to_numpy().all(axis=0)
        mean=gains.mean(0);se=gains.std(axis=0,ddof=1)/np.sqrt(30);valid=ident&(se>1e-15)
        boot=np.empty((20000,len(names)));maximum=np.zeros(20000)
        for start in range(0,20000,100):
            block=gains[draws[start:start+100]].mean(axis=1);boot[start:start+len(block)]=block
            maximum[start:start+len(block)]=np.max(np.abs((block[:,valid]-mean[valid])/se[valid]),axis=1)
        critical=float(np.quantile(maximum,.95));lo,hi=np.quantile(boot,[.025,.975],axis=0)
        phase_rows=[]
        for j,unit in enumerate(names):
            values=part[part.unit==unit].set_index('seed').sort_index();usable=bool(ident[j]);delta=values.spearman.to_numpy()-base.spearman.to_numpy()
            lower=float(mean[j]-critical*se[j]) if valid[j] else None;upper=float(mean[j]+critical*se[j]) if valid[j] else None
            category='NOT_IDENTIFIABLE' if not usable else ('NO_STABLE_INTERVAL' if not valid[j] else ('POSITIVE' if lower>0 else ('NEGATIVE' if upper<0 else 'UNCERTAIN')))
            row=dict(phase=phase,unit=unit,feature=values.feature.iloc[0],kind=values.kind.iloc[0],identifiable_seeds=int(values.identifiable.sum()),
                     paired_mean_gain=float(mean[j]) if usable else None,pointwise_CI_low=float(lo[j]) if usable else None,
                     pointwise_CI_high=float(hi[j]) if usable else None,simultaneous_CI_low=lower,simultaneous_CI_high=upper,
                     paired_median_gain=float(np.median(delta)) if usable else None,wins=int((delta>1e-12).sum()) if usable else None,
                     ties=int((abs(delta)<=1e-12).sum()) if usable else None,losses=int((delta< -1e-12).sum()) if usable else None,
                     candidate_mean_spearman=float(values.spearman.mean()),baseline_mean_spearman=float(base.spearman.mean()),
                     top10_recall_difference=float((values.top10_recall-base.top10_recall).mean()) if usable else None,
                     best10_regret_increase=float((values.best10_regret-base.best10_regret).mean()) if usable else None,classification=category)
            previous=paired_saved.loc[(phase,unit)]
            fields=['paired_mean_gain','pointwise_CI_low','pointwise_CI_high','simultaneous_CI_low','simultaneous_CI_high','candidate_mean_spearman','baseline_mean_spearman','top10_recall_difference','best10_regret_increase']
            check_numeric([row[k] for k in fields],previous[fields].to_numpy(float))
            phase_rows.append(row);summary_rows.append(row)
        phase_results[phase]=dict(maxT_critical=critical,baseline={k:float(base[k].mean()) for k in KEYS},
             classifications=pd.Series([x['classification'] for x in phase_rows]).value_counts().to_dict(),
             simultaneous_positive=[x for x in phase_rows if x['classification']=='POSITIVE'],
             largest_estimable_gain=sorted([x for x in phase_rows if x['paired_mean_gain'] is not None],key=lambda x:-x['paired_mean_gain'])[:10])
        del boot
    result=pd.DataFrame(summary_rows)
    t0=cost[cost.unit=='T0'].set_index('seed')['total_seconds']
    cost['paired_warm_runtime_ratio']=cost.total_seconds/cost.seed.map(t0)
    ratio=cost.groupby(['phase','unit']).paired_warm_runtime_ratio.agg(['count','median','mean']).reset_index().rename(columns={'count':'measured_cost_pairs','median':'median_warm_T0_cost_ratio','mean':'mean_warm_T0_cost_ratio'})
    result=result.merge(ratio,on=['phase','unit'],how='left');result.to_csv(out/'independent_paired_columns.csv',index=False)
    measured=cost[cost.state=='COMPLETE']
    record=dict(status='PASS_INDEPENDENT_SAVED_ARRAYS_AND_PAIRED_STATISTICS',outputs=len(allrows),seeds=60,accepted_measured=total_measured,
       accepted_identical_pipeline=total_inherited,prior_failed_prediction_attempts_retained=2,reused_source_rows_checked=95451,
       max_raw_view_mean_error=max_raw_mean_error,phases=phase_results,ledger=ledger,
       measured_unit_cost_totals={k:float(measured[k].sum()) for k in ['context_seconds','predict_seconds','total_seconds','CPU_seconds','CUDA_predict_ms']},
       peak_torch_allocated_GiB=float(measured.peak_torch_allocated_GiB.max()),peak_torch_reserved_GiB=float(measured.peak_torch_reserved_GiB.max()),
       full_cold_cost_determinable=False,missing_cost_scopes=['complete model loading/startup timing','complete feature extraction per deployed candidate','full failed attempt durations','full technical host peak'],
       audit_wall_seconds=time.perf_counter()-started,audit_CPU_seconds=time.process_time()-cpu,new_model_calls=0,original_full_round_complete=False)
    save(out/'COMPLETE.json',record);print(json.dumps({'status':record['status'],'audit_wall_seconds':record['audit_wall_seconds']}),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    try:run(a.root,a.output)
    except BaseException as exc:
        save(a.output/'FAILED.json',dict(status='SAVED_RECORD_REVIEW_FAILED',error=repr(exc),traceback=traceback.format_exc(),new_model_calls=0));raise


if __name__=='__main__':main()
