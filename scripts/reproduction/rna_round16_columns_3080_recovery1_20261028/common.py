"""Fixed narrow-input TabICL runtime and transactional result format."""
from pathlib import Path
import io,json,os,sys,time
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
TAG='rna_round16_columns_3080_recovery1_20261028'
OUT=ROOT/'reports'/TAG
CFG=ROOT/'configs/experiments'/TAG


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    delays=(.01,.02,.04,.08,.16,.32,.64)
    for attempt in range(len(delays)+1):
        try:
            tmp.replace(path)
            return attempt
        except PermissionError as exc:
            if getattr(exc,'winerror',None)!=5 or attempt==len(delays):raise
            print('[record_replace_retry] file='+path.name+' attempt='+str(attempt+1)+' winerror=5',flush=True)
            time.sleep(delays[attempt])


def plan():return json.loads((CFG/'plan.json').read_text(encoding='utf-8'))


def pack(pred,raw):
    stream=io.BytesIO();np.savez_compressed(stream,prediction=pred,raw_views=raw);return stream.getvalue()


class Runtime:
    def __init__(self,memory_GiB):
        p=plan();sys.path.insert(0,str(ROOT/p['source_path']/'src'))
        import torch
        from tabicl import TabICLRegressor
        from tabicl.__about__ import __version__
        assert __version__=='2.2.0'
        self.torch=torch;self.cls=TabICLRegressor
        torch.set_num_threads(1);torch.set_num_interop_threads(1)
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        torch.cuda.set_per_process_memory_fraction(memory_GiB*2**30/torch.cuda.get_device_properties(0).total_memory)
        start=time.perf_counter();model=self.cls(**self.kwargs(0));model._resolve_device();model._load_model()
        self.model=model.model_.eval();self.config=model.model_config_;self.path=model.model_path_
        self.load_seconds=time.perf_counter()-start

    def kwargs(self,seed):
        p=plan()
        return dict(p['inference_kwargs'],n_estimators=8,norm_methods=['none','power'],feat_shuffle_method='latin',
            outlier_threshold=4.,allow_auto_download=False,checkpoint_version='tabicl-regressor-v2-20260212.ckpt',
            device='cuda:0',random_state=int(seed),verbose=False,model_path=str(ROOT/p['weight_path']))

    def run(self,x,y,tr,te,seed,charge):
        t=self.torch;t.cuda.reset_peak_memory_stats();t.cuda.synchronize();start=time.perf_counter();cpu=time.process_time()
        model=self.cls(**self.kwargs(seed));model.model_=self.model;model.model_config_=self.config;model.model_path_=self.path
        model._load_model=lambda:None
        charge('contexts_attempted',1);begin=time.perf_counter();model.fit(x[tr],y[tr]);t.cuda.synchronize()
        fit_seconds=time.perf_counter()-begin;charge('contexts_completed',1)
        stats={k:model.y_scaler_.__dict__[k].copy() for k in ['mean_','scale_']}
        target=np.asarray(y[tr],np.float32).astype(float)
        assert np.allclose(stats['mean_'],[target.mean()],atol=1e-12,rtol=1e-12)
        parts=[];original=model._batch_forward
        def record(*args,**kwargs):
            result=original(*args,**kwargs);parts.append(np.asarray(result).copy());return result
        model._batch_forward=record
        charge('predicts_attempted',1);charge('views_charged',8)
        begin=time.perf_counter();event0=t.cuda.Event(enable_timing=True);event1=t.cuda.Event(enable_timing=True);event0.record()
        with t.inference_mode():pred=np.asarray(model.predict(x[te],output_type='mean'))
        event1.record();t.cuda.synchronize();seconds=time.perf_counter()-begin
        scaled=np.concatenate(parts,axis=0);assert scaled.shape==(8,len(te))
        raw=model.y_scaler_.inverse_transform(scaled.reshape(-1,1)).reshape(8,len(te))
        assert pred.shape==(len(te),) and np.isfinite(pred).all() and np.isfinite(raw).all()
        assert np.allclose(raw.mean(0),pred,atol=1e-6,rtol=1e-6)
        assert all(np.array_equal(stats[k],model.y_scaler_.__dict__[k]) for k in stats)
        charge('predicts_completed',1);charge('views_completed',8)
        cost={'context_seconds':fit_seconds,'predict_seconds':seconds,'total_seconds':time.perf_counter()-start,
          'CPU_seconds':time.process_time()-cpu,'CUDA_predict_ms':float(event0.elapsed_time(event1)),
          'peak_torch_allocated_GiB':t.cuda.max_memory_allocated()/2**30,'peak_torch_reserved_GiB':t.cuda.max_memory_reserved()/2**30,
          'active_columns':int(model.ensemble_generator_.X_.shape[1]),'raw_columns':int(x.shape[1]),'views':8}
        del model;return pred,raw,cost
