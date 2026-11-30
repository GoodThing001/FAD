"""One native FP32 TabICL context with persistent eight-view recording."""
import copy
import hashlib
import importlib.metadata
import random
import sys
import time
import numpy as np
from .common import OUT,read,write,features

def training_state(model):
    arrays={}; metadata={}
    def visit(value,path):
        if isinstance(value,np.ndarray): arrays[path]=value.copy()
        elif isinstance(value,np.generic): metadata[path]=value.item()
        elif value is None or isinstance(value,(str,int,float,bool)): metadata[path]=value
        elif isinstance(value,dict):
            for k,v in value.items(): visit(v,path+'/'+str(k))
        elif isinstance(value,(list,tuple)):
            for i,v in enumerate(value): visit(v,path+'/'+str(i))
        elif hasattr(value,'__dict__'):
            metadata[path+'/class']=type(value).__module__+'.'+type(value).__name__
            for k,v in vars(value).items():
                if k.endswith('_'): visit(v,path+'/'+k)
    visit(model.y_scaler_,'target');visit(model.X_encoder_,'encoder')
    visit(model.ensemble_generator_,'generator')
    return arrays,metadata

def same_state(a,b):
    return a[1]==b[1] and a[0].keys()==b[0].keys() and all(np.array_equal(a[0][k],b[0][k],equal_nan=True) for k in a[0])

def save_state(folder, prefix, state):
    np.savez_compressed(folder/(prefix+'.npz'),**state[0]);write(folder/(prefix+'.json'),state[1])

class FixedT:
    def __init__(self,scorer,resource,charge):
        from pathlib import Path
        self.charge=charge;self.resource=resource;self.scorer=scorer;self.timings=[]
        spec=scorer['TabICL'];identity_root=Path(resource['identity_root'])
        sys.path.insert(0,str(identity_root/spec['source_path']/'src'))
        import torch
        from tabicl import TabICLRegressor
        from tabicl.__about__ import __version__
        assert __version__=='2.2.0'
        packages={k:importlib.metadata.version(k) for k in spec['numeric_environment']}
        assert packages==spec['numeric_environment'],'frozen_numeric_environment'
        for rel,digest in read(OUT/'source_identity.json')['files'].items():
            assert hashlib.sha256((identity_root/rel).read_bytes()).hexdigest()==digest,'frozen_source_identity'
        weight=identity_root/spec['weight_path']
        assert hashlib.sha256(weight.read_bytes()).hexdigest()==spec['weight_sha256']
        self.t=torch;torch.set_num_threads(1);torch.set_num_interop_threads(1)
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        cap=resource['GPU_limit_GiB']*2**30;total=torch.cuda.get_device_properties(0).total_memory
        assert 0<cap<=total
        torch.cuda.set_per_process_memory_fraction(cap/total)
        random.seed(20261030);np.random.seed(20261030);torch.manual_seed(20261030);torch.cuda.manual_seed_all(20261030)
        kwargs=dict(spec['inference_kwargs'],n_estimators=8,norm_methods=['none','power'],feat_shuffle_method='latin',outlier_threshold=4.,
            allow_auto_download=False,checkpoint_version='tabicl-regressor-v2-20260212.ckpt',device='cuda:0',random_state=20261030,verbose=False,model_path=str(weight))
        self.model=TabICLRegressor(**kwargs)
        charge('model_loads_attempted');start=time.perf_counter();self.model._resolve_device();self.model._load_model();torch.cuda.synchronize()
        self.model.model_.eval();self.model._load_model=lambda:None
        charge('model_loads_completed');self.timings.append({'stage':'weight_load','wall_seconds':time.perf_counter()-start})
        self.parameters=[(n,p._version) for n,p in self.model.model_.named_parameters()]
        write(OUT/'model_identity_actual.json',{'version':__version__,'packages':packages,'kwargs':kwargs,'source_commit':spec['source_commit'],
            'parameter_dtypes':sorted({str(p.dtype) for p in self.model.model_.parameters()}),'AMP':False,'FA3':False,'TF32':False,'KV_cache':False,
            'device':str(torch.cuda.get_device_name(0)),'GPU_limit_GiB':resource['GPU_limit_GiB'],'model_random_state':20261030})

    def fit(self):
        z=np.load(OUT/'training_inputs.npz');self.charge('contexts_attempted');start=time.perf_counter();cpu=time.process_time()
        self.model.fit(z['X_train'],z['y_train']);self.t.cuda.synchronize();self.charge('contexts_completed')
        expected=z['y_train'].astype(np.float32).astype(np.float64)
        assert np.allclose(self.model.y_scaler_.mean_,[expected.mean()],atol=1e-12,rtol=1e-12)
        assert np.allclose(self.model.y_scaler_.scale_,[expected.std()],atol=1e-12,rtol=1e-12)
        self.baseline=training_state(self.model);save_state(OUT,'training_state_baseline',self.baseline)
        write(OUT/'fitted_contract_actual.json',{'rows':len(expected),'input_width':48,'processed_width':self.model.ensemble_generator_.X_.shape[1],
            'mean':self.model.y_scaler_.mean_,'scale':self.model.y_scaler_.scale_,'expected_mean':expected.mean(),'expected_scale':expected.std(),
            'D0_order':'candidate_id ascending','contexts':1,'optimizer_calls':0})
        self.timings.append({'stage':'fit_context','wall_seconds':time.perf_counter()-start,'CPU_seconds':time.process_time()-cpu})
        self.original_batch=self.model._batch_forward;self.original_inference=self.model.model_._inference_forward
        self.parts=[];self.forwards=0;self.observations=[]
        def batch(*args,**kwargs):
            result=self.original_batch(*args,**kwargs);self.parts.append(np.asarray(result).copy());return result
        def forward(*args,**kwargs):
            self.forwards+=int(args[0].shape[0]);self.observations.append({'dtype':str(args[0].dtype),'grad_enabled':self.t.is_grad_enabled(),'autocast':self.t.is_autocast_enabled('cuda')})
            return self.original_inference(*args,**kwargs)
        self.model._batch_forward=batch;self.model.model_._inference_forward=forward

    def predict(self,keys,folder):
        folder.mkdir(parents=True,exist_ok=False);x=features(keys)
        write(folder/'queries.json',{'codes':keys,'n_rows':len(keys),'ordering':'ACGU 12-site code','feature':'P12_48'})
        np.savez_compressed(folder/'inputs.npz',X_query=x,codes=np.array(keys))
        self.parts=[];self.forwards=0;self.observations=[]
        self.charge('predicts_attempted');self.charge('views_charged',8)
        started=time.perf_counter();cpu=time.process_time();begin=self.t.cuda.Event(enable_timing=True);end=self.t.cuda.Event(enable_timing=True)
        begin.record()
        try:
            with self.t.inference_mode(): pred=np.asarray(self.model.predict(x,output_type='mean'))
            end.record();self.t.cuda.synchronize()
            self.charge('predicts_returned')
            scaled=np.concatenate(self.parts,axis=0)
            raw=self.model.y_scaler_.inverse_transform(scaled.reshape(-1,1)).reshape(8,len(keys))
            np.savez_compressed(folder/'prediction.npz',prediction=pred,raw_views=raw,scaled_views=scaled,
                target_mean=self.model.y_scaler_.mean_,target_scale=self.model.y_scaler_.scale_)
            state=training_state(self.model);save_state(folder,'training_state_after',state)
            valid=same_state(self.baseline,state)
            cost={'wall_seconds':time.perf_counter()-started,'CPU_seconds':time.process_time()-cpu,'CUDA_ms':float(begin.elapsed_time(end)),
                'views':self.forwards,'training_statistics_unchanged':valid,'forward_observations':self.observations,
                'peak_torch_allocated_GiB':self.t.cuda.max_memory_allocated()/2**30,'peak_torch_reserved_GiB':self.t.cuda.max_memory_reserved()/2**30}
            write(folder/'cost.json',cost)
            assert self.forwards==8 and scaled.shape==(8,len(keys)) and pred.shape==(len(keys),) and np.isfinite(pred).all()
            assert all(v['dtype']=='torch.float32' and not v['grad_enabled'] and not v['autocast'] for v in self.observations)
            assert np.allclose(raw.mean(0),pred,atol=1e-5,rtol=1e-5) and valid
            self.charge('predicts_completed');self.charge('views_completed',8)
            self.timings.append(dict(stage='predict',block=str(folder.relative_to(OUT)),**cost))
            return dict(zip(keys,map(float,pred)))
        finally:
            self.parts=[]

    def close(self):
        final=[(n,p._version) for n,p in self.model.model_.named_parameters()]
        assert final==self.parameters and all(p.grad is None for p in self.model.model_.parameters())
        write(OUT/'weight_no_update.json',{'parameter_versions_unchanged':True,'gradients_all_none':True,'optimizer_calls':0})
        self.model._batch_forward=self.original_batch;self.model.model_._inference_forward=self.original_inference
        write(OUT/'model_stage_costs.json',self.timings)
