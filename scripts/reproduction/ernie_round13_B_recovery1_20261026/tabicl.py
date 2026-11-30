"""Fixed TabICLv2 development, predeclared refits, and fitted-state deployment."""
from pathlib import Path
import argparse,gc,sys,time
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from scripts.reproduction.ernie_round13_B_recovery1_20261026.common import Budget,REPORT,plan,out,read,write,stage_clock,timed,memory,TAB_ARMS

def stats(model):
    import numpy as np
    d={'y_mean':model.y_scaler_.mean_.copy(),'y_scale':model.y_scaler_.scale_.copy()}
    for k,v in model.ensemble_generator_.preprocessors_.items():d[k+'_mean']=v.standard_scaler_.mean_.copy();d[k+'_scale']=v.standard_scaler_.scale_.copy()
    return d

def fit_predict(runtime,x,y,train,test,seed,arm,folder,unit,save_model=True):
    import numpy as np,joblib
    from scripts.reproduction.tabicl_round10_20261025.model import Recorder,fitted_state
    b=Budget();torch=runtime.torch;torch.cuda.reset_peak_memory_stats();model=runtime.estimator(seed)
    b.reserve('contexts',unit)
    with torch.inference_mode():_,fit=timed(lambda:model.fit(x[train],y[train]),torch)
    b.complete('contexts',unit)
    before=stats(model)
    (folder/'models').mkdir(parents=True,exist_ok=True)
    if save_model:
        clock=time.perf_counter();model.save(folder/'models'/(unit+'.pkl'),save_model_weights=False,save_training_data=True,save_kv_cache=False);save_seconds=time.perf_counter()-clock
        joblib.dump(fitted_state(model,seed,train,test),folder/'models'/(unit+'_fitted_state.joblib'),compress=3)
    else:save_seconds=None
    recorder=Recorder(model);b.reserve('predicts',unit)
    with torch.inference_mode():(pred,views),prediction=timed(lambda:recorder.predict(x[test],True),torch)
    b.complete('predicts',unit)
    after=stats(model);assert all(np.array_equal(before[k],after[k]) for k in before),'query_changed_train_statistics'
    np.savez(folder/(unit+'_views.npz'),**views)
    np.savez(folder/(unit+'_train_stats.npz'),**before)
    resource={'fit':fit,'prediction':prediction,'model_save_seconds':save_seconds,'actual_logical_views':recorder.logical_views,'actual_predicts':recorder.predict_calls,**memory(torch)}
    write(folder/(unit+'_resource.json'),resource)
    recorder.close();del recorder,model;gc.collect();torch.cuda.empty_cache()
    return pred,resource

def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['development','replay','deploy'],required=True);p.add_argument('--phase',choices=['random','motif']);p.add_argument('--seed',type=int);p.add_argument('--arm',choices=TAB_ARMS);p.add_argument('--query');p.add_argument('--features');p.add_argument('--output',required=True);p.add_argument('--log-dir',required=True);a=p.parse_args()
    folder=ROOT/a.log_dir;folder.mkdir(parents=True,exist_ok=True);stage=Path(a.log_dir).parts[-2]
    with stage_clock(stage,model=True) as stage_started:
        import numpy as np,pandas as pd
        from scripts.reproduction.tabicl_round10_20261025.model import Runtime,Recorder
        runtime,startup=timed(Runtime);torch=runtime.torch
        cold_runtime=time.perf_counter()-stage_started
        write(folder/'runtime.json',{'measured':startup,'cold_runtime_initialization_seconds':cold_runtime,**runtime.startup})
        from scripts.reproduction.ernie_round13_B_recovery1_20261026.data_io import frame,split,matrices,persist
        if a.mode in ['development','replay']:
            df=frame();x=matrices();y=df.gbsa.to_numpy(float);rows=[]
            seeds=plan()[a.phase+'_seeds'] if a.mode=='development' else plan()['audit_seeds']
            for seed in seeds:
                train,test,_,phase=split(seed)
                for arm in TAB_ARMS:
                    unit=f'{phase}_{seed}_{arm}'
                    pred,cost=fit_predict(runtime,x[arm],y,train,test,seed,arm,folder,unit,a.mode=='development')
                    if a.mode=='development':
                        rows.append(persist(folder,df,seed,arm,pred,{'fit_seconds':cost['fit']['wall_seconds'],'prediction_seconds':cost['prediction']['wall_seconds'],'runtime_startup_seconds':cold_runtime,'raw_columns':x[arm].shape[1]}))
                    else:
                        original=pd.read_csv(out(phase)/'cells'/(unit+'.csv'),float_precision='round_trip')
                        if not np.allclose(pred,original.prediction,atol=1e-4,rtol=1e-5):raise AssertionError('independent_context_replay')
                        pd.DataFrame({'canonical_index':test,'prediction':pred}).to_csv(folder/(unit+'_replay.csv'),index=False,float_format='%.17g')
                        rows.append({'seed':seed,'phase':phase,'recipe_id':arm,'status':'PASS','max_abs_difference':float(np.max(abs(pred-original.prediction.to_numpy())))})
                    pd.DataFrame(rows).to_csv(ROOT/a.output,index=False,float_format='%.17g')
                print(phase,seed,'four frozen TabICL flows complete',flush=True)
        else:
            from scripts.reproduction.structure_features_round13_20261026.readouts import p12,ernie_raw_prior_pairs
            q=read(ROOT/a.query);clock=time.perf_counter();base=np.stack([p12(s) for s in q['sequences']])
            if a.arm=='T':matrix=base
            elif a.arm=='M_B_PRIOR':matrix=np.concatenate([base,np.stack([ernie_raw_prior_pairs(s) for s in q['sequences']])],1)
            else:matrix=np.concatenate([base,np.load(ROOT/a.features)],1)
            feature_seconds=time.perf_counter()-clock
            _,_,_,phase=split(a.seed);unit=f'{phase}_{a.seed}_{a.arm}'
            model,restore=timed(lambda:runtime.cls.load(out(phase)/'models'/(unit+'.pkl')),torch)
            before=stats(model);recorder=Recorder(model);budget=Budget();budget.reserve('predicts',stage)
            with torch.inference_mode():(pred,views),predict=timed(lambda:recorder.predict(matrix,True),torch)
            budget.complete('predicts',stage);assert all(np.array_equal(v,stats(model)[k]) for k,v in before.items())
            original=pd.read_csv(out(phase)/'cells'/(unit+'.csv'),float_precision='round_trip')
            expected=original.prediction.to_numpy()[:len(pred)]
            assert np.allclose(pred,expected,atol=1e-4,rtol=1e-5),'restored_deployment_prediction'
            np.savez(folder/'prediction.npz',prediction=pred,**views)
            write(folder/'deployment.json',{'seed':a.seed,'arm':a.arm,'n_query':len(pred),'feature_seconds':feature_seconds,'state_restore':restore,'prediction':predict,'context_fit_called':False,'actual_views':recorder.logical_views,'runtime':startup,**memory(torch)})
            recorder.close();pd.DataFrame([{'status':'PASS','seed':a.seed,'arm':a.arm,'n_query':len(pred)}]).to_csv(ROOT/a.output,index=False)
if __name__=='__main__':main()
