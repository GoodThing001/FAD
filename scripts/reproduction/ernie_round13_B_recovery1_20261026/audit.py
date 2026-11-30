"""Independent metrics, split/state audit and saved-reference prediction replay."""
from pathlib import Path
import argparse,sys,time
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from scripts.reproduction.ernie_round13_B_recovery1_20261026.common import Budget,REPORT,plan,out,read,write,stage_clock,ARMS,TAB_ARMS

def independent_metrics(y,p,ix,energy=True):
    import numpy as np
    from scipy.stats import rankdata,pearsonr
    a=np.lexsort((ix,np.round(y,12)));b=np.lexsort((ix,np.round(p,12)));k=int(np.ceil(.1*len(ix)))
    d={'spearman':0.0 if np.ptp(p)==0 or np.ptp(y)==0 else float(pearsonr(rankdata(y),rankdata(p))[0]),'top10_recall':len(set(a[:k])&set(b[:k]))/k,'best10_regret':float(min(y[b[:10]])-min(y))}
    if energy:d.update(mae=float(np.mean(abs(y-p))),rmse=float(np.sqrt(np.mean((y-p)**2))))
    return d

def audit_state(state,x,y,train,test,seed,views_path,prediction):
    import numpy as np
    from sklearn.preprocessing import StandardScaler
    from tabicl._sklearn.preprocessing import TransformToNumerical,UniqueFeatureFilter,EnsembleGenerator,PreprocessingPipeline
    assert np.array_equal(state['train'],train) and np.array_equal(state['test'],test)
    assert state['kwargs']=={**plan()['public_model']['model_kwargs'],'random_state':seed}
    target=StandardScaler().fit(y[train].astype(np.float32).reshape(-1,1))
    for key in ['mean_','scale_','var_']:assert np.allclose(getattr(state['y_scaler'],key),getattr(target,key),atol=1e-10,rtol=1e-10)
    encoder=TransformToNumerical().fit(x[train]);encoded=encoder.transform(x[train])
    assert np.allclose(state['X_encoder'].tfm_.statistics_,encoder.tfm_.statistics_)
    unique=UniqueFeatureFilter().fit(encoded);active=unique.features_to_keep_
    assert np.array_equal(active,state['unique_filter'].features_to_keep_)
    generator=EnsembleGenerator(n_estimators=8,norm_methods=['none','power'],feat_shuffle_method='latin',outlier_threshold=4.,random_state=seed,classification=False).fit(encoded,target.transform(y[train].astype(np.float32).reshape(-1,1)).ravel())
    views=[{'normalization':method,'feature_permutation':list(pattern)} for method,patterns in generator.feature_shuffles_.items() for pattern in patterns]
    assert views==state['views'] and len(views)==8
    for method,saved in state['preprocessors'].items():
        fresh=PreprocessingPipeline(normalization_method=method,outlier_threshold=4.,random_state=seed).fit(encoded[:,active])
        for key in ['mean_','scale_']:assert np.allclose(getattr(fresh.standard_scaler_,key),getattr(saved.standard_scaler_,key),atol=1e-10,rtol=1e-10)
        if method=='power':assert np.allclose(fresh.normalizer_.lambdas_,saved.normalizer_.lambdas_,atol=1e-9)
        for key in ['means_','stds_','lower_bounds_','upper_bounds_']:assert np.allclose(getattr(fresh.outlier_remover_,key),getattr(saved.outlier_remover_,key))
        query=encoder.transform(x[test])[:,active]
        assert np.allclose(fresh.transform(query),saved.transform(query))
    with np.load(views_path) as saved:
        assert saved['scaled'].shape==saved['raw'].shape==(8,len(test))
        raw=target.inverse_transform(saved['scaled'].reshape(-1,1)).reshape(8,len(test))
        assert np.allclose(raw,saved['raw'],atol=1e-10,rtol=1e-10)
        assert np.allclose(raw.mean(0),prediction,atol=1e-6,rtol=1e-6)

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--log-dir',required=True);a=p.parse_args()
    with stage_clock('independent_audit'):
        import numpy as np,pandas as pd,joblib
        from scipy.spatial.distance import cdist
        from scipy.stats import rankdata
        from sklearn.model_selection import train_test_split,GroupShuffleSplit
        from sklearn.preprocessing import StandardScaler
        frozen=plan();sys.path.insert(0,str(ROOT/frozen['public_model']['source_path']/'src'))
        from scripts.reproduction.ernie_round13_B_recovery1_20261026.data_io import frame,matrices
        from scripts.reproduction.structure_features_round13_20261026.readouts import ernie_raw_prior_pairs,POSITIONS
        df=frame();y=df.gbsa.to_numpy(float);x=matrices();codes=x['T'].reshape(2004,12,4).argmax(2);groups=df.Sequence.str[114:119].to_numpy()
        assert read(out('extract')/'candidate_order.json')['candidate_id']==df.candidate_id.tolist()
        assert read(out('extract')/'candidate_order.json')['sequence']==df.Sequence.tolist()
        prior=np.stack([ernie_raw_prior_pairs(s) for s in df.Sequence]);assert np.array_equal(prior,np.load(out('extract')/'PRIOR_features.npy'))
        for state in ['PT','RND']:
            features=np.load(out('extract')/(state+'_features.npy'));assert features.shape==(2004,66) and np.isfinite(features).all()
            for i in [0,1001,2003]:
                with np.load(out('extract')/(state+f'_certificate_{i}.npz')) as c:
                    raw=c['raw'].astype(np.float64);manual=np.array([.5*(raw[p,q]+raw[q,p]) for j,p in enumerate(POSITIONS) for q in POSITIONS[j+1:]],dtype=np.float32)
                    assert np.array_equal(manual,features[i])
            assert np.allclose(np.load(out('feature_audit')/(state+'_features.npy')),features[[0,1001,2003]],atol=1e-5,rtol=1e-5)
        refmats={'B_XGB':x['T'],'B_CAT':np.load(out('prepare')/'PE.npy'),'B_RF':np.load(out('prepare')/'PKE.npy')}
        assert [refmats[k].shape[1] for k in refmats]==[48,1652,1736]
        rows=[];distance_rows=[];ref_replays=0;tree_timing=[];max_ref_difference=0
        for phase in ['random','motif']:
            assert (ROOT/'runs'/('ernie_round13_B_recovery1_20261026_'+phase)/'DONE').exists()
            for seed in frozen[phase+'_seeds']:
                if phase=='random':train,test=train_test_split(np.arange(2004),test_size=.2,random_state=seed)
                else:train,test=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=seed).split(np.arange(2004),groups=groups));assert set(groups[train]).isdisjoint(groups[test])
                split=read(REPORT/'splits'/f'{seed}.json');assert np.array_equal(train,split['train']) and np.array_equal(test,split['test'])
                distance=np.rint(cdist(codes[test],codes[train],'hamming').min(1)*12).astype(int);assert np.array_equal(distance,split['min_train_hamming'])
                predictions={}
                for arm in ARMS:
                    folder=out(phase) if arm in TAB_ARMS else out('trees');unit=f'{phase}_{seed}_{arm}';row=read(folder/'cells'/(unit+'.json'));saved=pd.read_csv(folder/'cells'/(unit+'.csv'),float_precision='round_trip')
                    assert np.array_equal(saved.canonical_index,test) and saved.candidate_id.tolist()==df.candidate_id.iloc[test].tolist()
                    assert np.array_equal(saved.truth.to_numpy(),y[test]) and np.array_equal(saved.min_train_hamming,distance)
                    prediction=saved.prediction.to_numpy();assert np.isfinite(prediction).all();predictions[arm]=prediction
                    metric=independent_metrics(y[test],prediction,test,arm!='B_FUSION')
                    for key,value in metric.items():assert abs(row[key]-value)<1e-9
                    if arm=='B_FUSION':assert 'mae' not in row and 'rmse' not in row
                    rows.append({**row,**metric})
                    for label,mask in [('1',distance==1),('2',distance==2),('>=3',distance>=3)]:
                        n=int(mask.sum());d={'phase':phase,'seed':seed,'recipe_id':arm,'distance':label,'n_test':n,'status':'EVALUATED' if n>=20 else 'INSUFFICIENT_ROWS'}
                        if n>=20:d.update(independent_metrics(y[test][mask],prediction[mask],test[mask],arm!='B_FUSION'))
                        distance_rows.append(d)
                    if arm in TAB_ARMS:
                        state=joblib.load(folder/'models'/(unit+'_fitted_state.joblib'));audit_state(state,x[arm],y,train,test,seed,folder/(unit+'_views.npz'),prediction)
                        if seed in frozen['audit_seeds']:
                            again=pd.read_csv(out('context_audit')/(unit+'_replay.csv'),float_precision='round_trip');assert np.array_equal(again.canonical_index,test) and np.allclose(again.prediction,prediction,atol=1e-4,rtol=1e-5)
                fused=sum(rankdata(predictions[k])/len(test) for k in refmats)/3;assert np.max(abs(fused-predictions['B_FUSION']))<1e-12
                bundle=joblib.load(out('trees')/'models'/f'{seed}.joblib')
                for arm,member in bundle.items():
                    matrix=refmats[arm];assert np.array_equal(member['train'],train) and np.array_equal(member['test'],test)
                    active=np.flatnonzero(np.ptp(matrix[train],axis=0)>1e-10);scale=StandardScaler().fit(matrix[train][:,active]);assert np.array_equal(active,member['active']) and np.allclose(scale.mean_,member['scaler'].mean_) and np.allclose(scale.scale_,member['scaler'].scale_)
                    family={'B_XGB':'XGB','B_CAT':'CatBoost','B_RF':'RF'}[arm];params=member['model'].get_params();assert all(params[k]==v for k,v in frozen['tree_parameters'][family].items())
                    again=member['model'].predict(member['scaler'].transform(matrix[test][:,active]));difference=float(np.max(abs(again-predictions[arm])));max_ref_difference=max(max_ref_difference,difference);assert difference<1e-9;ref_replays+=1
                if seed in frozen['timing_seeds']:
                    from scripts.reproduction.refresh_features_20261021 import sequence_blocks
                    from scripts.reproduction.tabicl_round10_20261025.common import p12
                    for size in [1,401]:
                        qidx=test[:size];start=time.perf_counter();fresh,_=sequence_blocks(df.Sequence.iloc[qidx]);compact=p12(df.Sequence.iloc[qidx]);made={'B_XGB':compact,'B_CAT':np.concatenate([fresh[k] for k in 'PE'],1),'B_RF':np.concatenate([fresh[k] for k in 'PKE'],1)};assembly=time.perf_counter()-start;tp={}
                        for arm,member in bundle.items():
                            clock=time.perf_counter();model=member['model'];tp[arm]=model.predict(member['scaler'].transform(made[arm][:,member['active']]));seconds=time.perf_counter()-clock
                            assert np.allclose(tp[arm],predictions[arm][:size],atol=1e-9,rtol=1e-9);tree_timing.append({'seed':seed,'n_query':size,'recipe_id':arm,'prediction_seconds':seconds,'shared_feature_seconds':assembly,'fits':0})
                write(REPORT/'audit_progress.json',{'seed':seed,'complete_prediction_cells':len(rows),'reference_replays':ref_replays})
        metrics=pd.DataFrame(rows);assert len(metrics)==480
        metrics.to_csv(REPORT/'independently_recomputed_metrics.csv',index=False,float_format='%.17g');pd.DataFrame(distance_rows).to_csv(REPORT/'distance_strata.csv',index=False,float_format='%.17g');pd.DataFrame(tree_timing).to_csv(REPORT/'reference_timing.csv',index=False,float_format='%.17g')
        ledger=Budget().check();expected={'encoder_inputs':6426,'contexts':264,'predicts':288,'logical_views':2304,'tree_fits':180};assert ledger['attempts']==ledger['completed']==expected
        events=[__import__('json').loads(line) for line in (REPORT/'attempts.jsonl').read_text().splitlines()]
        for status in ['ATTEMPTED','COMPLETED']:
            total={k:0 for k in expected}
            for event in events:
                if event['status']==status:
                    total[event['kind']]+=event['n']
                    if event['kind']=='predicts':total['logical_views']+=8*event['n']
            assert total==expected,'independent_attempt_log_totals'
        assert ref_replays==180 and len(tree_timing)==18
        result={'status':'PASS','prediction_cells':480,'TabICL_states_checked':240,'independent_context_replays':24,'full_table_feature_rows_per_state':2004,'independent_feature_reextract_inputs':6,'saved_tree_prediction_replays':ref_replays,'max_reference_replay_difference':max_ref_difference,'ledger':ledger,'new_model_calls_in_CPU_audit':0,'missing_values_not_zero_filled':True}
        write(REPORT/'independent_audit.json',result)
        from scripts.reproduction.ernie_round13_B_recovery1_20261026.analysis import summarize
        summarize(metrics,result)
        pd.DataFrame([{'status':'PASS','prediction_cells':480}]).to_csv(ROOT/a.output,index=False)
if __name__=='__main__':main()
