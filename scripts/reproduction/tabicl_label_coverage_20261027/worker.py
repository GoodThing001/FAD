"""Single GPU, fresh per-prefix contexts and bounded saved predictions."""
import argparse,copy,hashlib,importlib.metadata,json,os,pickle,random,sys,time,traceback
import numpy as np
import pandas as pd
from .common import ROOT,CFG,OUT,read,write,metric


class Runtime:
    def __init__(self,p):
        started=time.perf_counter();cpu=time.process_time();self.plan=p
        sys.path.insert(0,str(ROOT/p['source_path']/'src'))
        import torch
        from tabicl import TabICLRegressor
        from tabicl.__about__ import __version__
        from scripts.reproduction.tabicl_round10_20261025.model import Recorder
        assert __version__=='2.2.0';self.torch=torch;self.cls=TabICLRegressor;self.Recorder=Recorder
        assert {k:importlib.metadata.version(k) for k in p['numeric_environment']}==p['numeric_environment'],'frozen_numeric_environment'
        assert hashlib.sha256((ROOT/p['weight_path']).read_bytes()).hexdigest().lower()==p['weight_sha256'].lower(),'pinned_checkpoint_identity'
        torch.set_num_threads(1);torch.set_num_interop_threads(1)
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        torch.cuda.set_per_process_memory_fraction(28*2**30/torch.cuda.get_device_properties(0).total_memory)
        model=self.cls(**self.kwargs(0));model._resolve_device();begin=time.perf_counter();model._load_model();torch.cuda.synchronize()
        self.model=model.model_.eval();self.model_config=model.model_config_;self.model_path=model.model_path_
        self.startup={'runtime_setup_wall_seconds':time.perf_counter()-started,'runtime_setup_CPU_seconds':time.process_time()-cpu,
            'weight_load_seconds':time.perf_counter()-begin,'tabicl_version':__version__,
            'packages':{k:importlib.metadata.version(k) for k in ['torch','numpy','pandas','scipy','scikit-learn','einops']}}

    def kwargs(self,seed):
        return dict(self.plan['inference_kwargs'],n_estimators=8,norm_methods=['none','power'],feat_shuffle_method='latin',outlier_threshold=4.,
            allow_auto_download=False,checkpoint_version='tabicl-regressor-v2-20260212.ckpt',device='cuda:0',
            random_state=int(seed),verbose=False,model_path=str(ROOT/self.plan['weight_path']))

    def run(self,x,y,tr,te,seed,folder,ledger):
        t=self.torch;t.cuda.reset_peak_memory_stats();t.cuda.synchronize();started=time.perf_counter();cpu=time.process_time()
        random.seed(seed);np.random.seed(seed);t.manual_seed(seed);t.cuda.manual_seed_all(seed)
        est=self.cls(**self.kwargs(seed));est.model_=self.model;est.model_config_=self.model_config;est.model_path_=self.model_path;est._load_model=lambda:None
        ledger('contexts_attempted',1)
        clock=time.perf_counter();est.fit(x[tr],y[tr]);t.cuda.synchronize();fit=time.perf_counter()-clock;ledger('contexts_completed',1)
        before={k:est.y_scaler_.__dict__[k].copy() for k in ['mean_','scale_']}
        expected=y[tr].astype(np.float32).astype(np.float64)
        assert np.allclose(before['mean_'],[expected.mean()],atol=1e-12,rtol=1e-12)
        assert np.allclose(before['scale_'],[expected.std() if expected.std()!=0 else 1.],atol=1e-12,rtol=1e-12)
        recorder=self.Recorder(est);ledger('predicts_attempted',1);ledger('views_charged',8)
        begin=t.cuda.Event(enable_timing=True);end=t.cuda.Event(enable_timing=True);begin.record();clock=time.perf_counter()
        try:
            with t.inference_mode():pred,parts=recorder.predict(x[te],capture=True)
            end.record();t.cuda.synchronize()
        finally:recorder.close()
        prediction_seconds=time.perf_counter()-clock;ledger('predicts_completed',1);ledger('views_completed',8)
        assert all(np.array_equal(before[k],est.y_scaler_.__dict__[k]) for k in before)
        np.savez_compressed(folder/'prediction.npz',prediction=pred,raw_views=parts['raw'],scaled_views=parts['scaled'],canonical_index=te,truth=y[te])
        gen=est.ensemble_generator_;preprocessors=copy.deepcopy(gen.preprocessors_)
        for obj in preprocessors.values():obj.__dict__.pop('X_transformed_',None)
        with (folder/'training_preprocessing.pkl').open('xb') as stream:
            pickle.dump({'X_encoder':est.X_encoder_,'unique_filter':gen.unique_filter_,'preprocessors':preprocessors,
                'y_scaler':est.y_scaler_,'feature_shuffles':gen.feature_shuffles_},stream)
        np.savez_compressed(folder/'training_statistics.npz',actual_mean=before['mean_'],actual_scale=before['scale_'],
            active_mask=np.ptp(x[tr],axis=0)!=0,ensemble_training_X=gen.X_)
        cost={'context_seconds':fit,'prediction_seconds':prediction_seconds,'CUDA_predict_ms':float(begin.elapsed_time(end)),
            'model_and_record_wall_seconds':time.perf_counter()-started,'CPU_seconds':time.process_time()-cpu,
            'peak_torch_allocated_GiB':t.cuda.max_memory_allocated()/2**30,'peak_torch_reserved_GiB':t.cuda.max_memory_reserved()/2**30,
            'views':8,'active_columns':int(gen.X_.shape[1]),'weights_resident':True}
        del est
        return pred,cost


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['main','repeat'],required=True);a=parser.parse_args()
    plan=read(CFG/'frozen_plan.json');schedule=read(OUT/'nested_schedule.json');splits=read(CFG/'shared_outer_splits.json')
    ledger_path=OUT/'call_ledger.json'
    count=read(ledger_path)
    count['model_loads_attempted']+=1;write(ledger_path,count)
    runtime=Runtime(plan);count['model_loads_completed']+=1;write(ledger_path,count);write(OUT/(a.stage+'_runtime.json'),runtime.startup)
    z=np.load(ROOT/plan['feature_cache']);frame=pd.read_csv(ROOT/plan['data_path']);x=z['P'];y=frame.gbsa.to_numpy(float)
    current={};stage_start=time.perf_counter();completed_stage=0;stage_total=300 if a.stage=='main' else 6
    def charge(key,n):
        if time.time()>plan['deadline_unix']:raise TimeoutError('total_wall_boundary')
        count[key]+=n
        limit=2448 if key.startswith('views') else 306
        assert count[key]<=limit,'call_budget_'+key
        write(ledger_path,count);write(OUT/'active_action.json',dict(current,stage=a.stage,time_unix=time.time(),ledger=count))
    try:
        for key,item in schedule.items():
            seed=int(key);phase=item['phase']
            if a.stage=='repeat' and seed not in plan['repeat_seeds']:continue
            for level in (plan['execution_level_order'] if a.stage=='main' else ['FULL']):
                current.update(seed=seed,level=level)
                if a.stage=='main' and time.time()>plan['main_deadline_unix']:raise TimeoutError('main_phase_reserves_final_hour')
                tr=item['levels'][str(level)];te=np.array(splits[key]['test'])
                folder=OUT/a.stage/key/str(level);folder.mkdir(parents=True,exist_ok=False)
                if tr is None:
                    write(folder/'UNEXECUTABLE.json',{'reason':'nominal size exceeds exact outer training availability'});continue
                tr=np.array(tr);start=time.perf_counter();cpu=time.process_time()
                np.savez_compressed(folder/'exact_inputs.npz',train=tr,test=te,X_train=x[tr],y_train=y[tr],X_query=x[te],truth=y[te],
                    train_candidate_id=frame.candidate_id.to_numpy(dtype=str)[tr],query_candidate_id=frame.candidate_id.to_numpy(dtype=str)[te])
                pred,cost=runtime.run(x,y,tr,te,seed,folder,charge)
                result=metric(y[te],pred,te)
                record={'seed':seed,'phase':phase,'level':str(level),'n_train':len(tr),'n_test':len(te),'stage':a.stage,'metrics':result,'cost':cost,
                    'unit_execution_wall_seconds':time.perf_counter()-start,'unit_execution_CPU_seconds':time.process_time()-cpu,
                    'runtime_setup_seconds_separate':runtime.startup['runtime_setup_wall_seconds'],
                    'standalone_measured_component_seconds':runtime.startup['runtime_setup_wall_seconds']+time.perf_counter()-start,
                    'standalone_component_scope':'assembled measured runtime setup + resident unit execution; not directly measured process-cold E2E',
                    'cold_process_E2E_seconds':None}
                write(folder/'record.json',record);write(folder/'COMPLETE.json',{'status':'COMPLETE_UNIT','views':8})
                completed_stage+=1;write(OUT/'progress.json',{'stage':a.stage,'completed_stage_units':completed_stage,'stage_total':stage_total,
                    'seed':seed,'level':str(level),'time_unix':time.time(),'ledger':count})
                if a.stage=='main' and completed_stage>=2:
                    elapsed=time.perf_counter()-stage_start;remaining=stage_total-completed_stage
                    projected=elapsed/completed_stage*(remaining+6)
                    write(OUT/'throughput_projection.json',{'completed_main_units':completed_stage,'elapsed_seconds':elapsed,
                        'projected_remaining_model_seconds':projected,'projection_not_guarantee':True})
                    if time.time()+projected+900>plan['deadline_unix']:raise TimeoutError('observed_throughput_cannot_fit_budget')
        write(OUT/(a.stage+'_COMPLETE.json'),{'status':'COMPLETE_STAGE','units':completed_stage,'ledger':count})
    except BaseException as exc:
        write(OUT/(a.stage+'_FAILED.json'),{'status':'PARTIAL','reason':repr(exc),'action':current,'ledger':count,'traceback':traceback.format_exc()});raise


if __name__=='__main__':main()
