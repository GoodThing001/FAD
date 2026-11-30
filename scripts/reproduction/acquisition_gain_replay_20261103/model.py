"""One resident weight image, fresh independent native contexts and saved eight views."""
import copy
import hashlib
import importlib.metadata
import pickle
import random
import sys
import time
import numpy as np
from .common import CFG,OUT,read,write,features

class Runtime:
    def __init__(self,ledger,stage):
        from pathlib import Path
        self.ledger=ledger;self.stage=stage;self.plan=read(CFG/'frozen_plan.json');self.spec=read(CFG/'scorer.json')['TabICL']
        self.identity=Path(self.plan['identity_root']);sys.path.insert(0,str(self.identity/self.spec['source_path']/'src'))
        import torch
        from tabicl import TabICLRegressor
        from tabicl.__about__ import __version__
        assert __version__=='2.2.0'
        packages={k:importlib.metadata.version(k) for k in self.spec['numeric_environment']}
        assert packages==self.spec['numeric_environment'],'numeric_environment'
        for relative,digest in read(CFG/'source_identity.json')['files'].items():
            assert hashlib.sha256((self.identity/relative).read_bytes()).hexdigest()==digest,'pinned_official_source'
        assert hashlib.sha256((self.identity/self.spec['weight_path']).read_bytes()).hexdigest()==self.spec['weight_sha256']
        self.t=torch;self.cls=TabICLRegressor
        torch.set_num_threads(1);torch.set_num_interop_threads(1)
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        free,total=torch.cuda.mem_get_info(0)
        from scripts.reproduction.rna_vns_ils_20261102.budget import gpu_limit
        cap=gpu_limit(total/2**30,free/2**30)*2**30
        assert 0<cap<total;torch.cuda.set_per_process_memory_fraction(cap/total)
        self.ledger.charge('model_loads_attempted');wall=time.perf_counter();cpu=time.process_time()
        est=self.cls(**self.kwargs(20261030));est._resolve_device();est._load_model();torch.cuda.synchronize()
        self.weight=est.model_.eval();self.model_config=est.model_config_;self.model_path=est.model_path_
        self.versions=[(n,p._version) for n,p in self.weight.named_parameters()]
        assert all(p.dtype==torch.float32 for p in self.weight.parameters())
        self.ledger.charge('model_loads_completed')
        write(OUT/(stage+'_runtime.json'),{'packages':packages,'version':__version__,'GPU_name':torch.cuda.get_device_name(0),
              'GPU_limit_GiB':cap/2**30,'GPU_free_at_admission_GiB':free/2**30,'weight_load_wall_seconds':time.perf_counter()-wall,'weight_load_CPU_seconds':time.process_time()-cpu,
              'identity_root':str(self.identity),'source_commit':self.spec['source_commit'],'weight_sha256':self.spec['weight_sha256'],'numeric_dtype':'float32'})

    def kwargs(self,seed):
        return dict(self.spec['inference_kwargs'],n_estimators=8,norm_methods=['none','power'],feat_shuffle_method='latin',outlier_threshold=4.,
                    allow_auto_download=False,checkpoint_version='tabicl-regressor-v2-20260212.ckpt',device='cuda:0',random_state=int(seed),verbose=False,
                    model_path=str(self.identity/self.spec['weight_path']))

    def fit(self,code_array,labels,ids,seed,folder):
        assert list(ids)==sorted(ids),'candidate_id_training_order'
        folder.mkdir(parents=True,exist_ok=False);t=self.t
        random.seed(int(seed));np.random.seed(int(seed));t.manual_seed(int(seed));t.cuda.manual_seed_all(int(seed))
        est=self.cls(**self.kwargs(seed));est.model_=self.weight;est.model_config_=self.model_config;est.model_path_=self.model_path;est._load_model=lambda:None
        self.ledger.charge('contexts_attempted');wall=time.perf_counter();cpu=time.process_time()
        x=features(code_array);labels=np.asarray(labels,dtype=np.float64)
        np.savez_compressed(folder/'inputs.npz',codes=code_array,labels=labels,candidate_id=np.asarray(ids))
        est.fit(x,labels);t.cuda.synchronize()
        expected=labels.astype(np.float32).astype(np.float64)
        assert np.allclose(est.y_scaler_.mean_,[expected.mean()],atol=1e-12,rtol=1e-12)
        assert np.allclose(est.y_scaler_.scale_,[expected.std() or 1.],atol=1e-12,rtol=1e-12)
        self.ledger.charge('contexts_completed')
        gen=est.ensemble_generator_;preprocessors=copy.deepcopy(gen.preprocessors_)
        for obj in preprocessors.values():obj.__dict__.pop('X_transformed_',None)
        with (folder/'preprocessing.pkl').open('xb') as handle:pickle.dump({'X_encoder':est.X_encoder_,'unique_filter':gen.unique_filter_,
                    'preprocessors':preprocessors,'target':est.y_scaler_,'feature_shuffles':gen.feature_shuffles_},handle)
        np.savez_compressed(folder/'statistics.npz',mean=est.y_scaler_.mean_,scale=est.y_scaler_.scale_,processed_X=gen.X_)
        write(folder/'context.json',{'seed':seed,'rows':len(labels),'active_columns':gen.X_.shape[1],'native_input_width':48,
              'wall_seconds':time.perf_counter()-wall,'CPU_seconds':time.process_time()-cpu,'training_order':'candidate_id','optimizer_calls':0})
        return Context(self,est,folder)

    def close(self):
        assert self.versions==[(n,p._version) for n,p in self.weight.named_parameters()]
        assert all(p.grad is None for p in self.weight.parameters())
        write(OUT/(self.stage+'_weight_no_update.json'),{'parameter_versions_unchanged':True,'gradients_all_none':True,'optimizer_calls':0})

class Context:
    def __init__(self,runtime,estimator,folder):self.runtime=runtime;self.est=estimator;self.folder=folder;self.cache=[]
    def predict(self,code_array,ids,name):
        assert len(ids)==len(code_array)
        for saved_codes,saved_ids,saved_prediction,saved_name in self.cache:
            if np.array_equal(saved_codes,code_array) and np.array_equal(saved_ids,ids):
                destination=self.folder/name;destination.mkdir(exist_ok=False)
                write(destination/'reuse.json',{'source_query_directory':saved_name,'same_context':True,'exact_codes_and_ids_equal':True,'rows':len(ids),'physical_predictions_added':0})
                return saved_prediction.copy()
        order=np.lexsort(code_array[:,::-1].T);inverse=np.argsort(order)
        ordered=code_array[order];ids=np.asarray(ids)[order];result=[];runtime=self.runtime;t=runtime.t
        destination=self.folder/name;destination.mkdir(exist_ok=False)
        before=(self.est.y_scaler_.mean_.copy(),self.est.y_scaler_.scale_.copy())
        for start in range(0,len(ordered),256):
            query=ordered[start:start+256];parts=[];observations=[]
            original_batch=self.est._batch_forward;original_forward=runtime.weight._inference_forward
            def batch(*args,**kwargs):
                output=original_batch(*args,**kwargs);parts.append(np.asarray(output).copy());return output
            def forward(*args,**kwargs):
                observations.append({'batch':int(args[0].shape[0]),'dtype':str(args[0].dtype),'grad':t.is_grad_enabled(),'amp':t.is_autocast_enabled('cuda')})
                return original_forward(*args,**kwargs)
            self.est._batch_forward=batch;runtime.weight._inference_forward=forward
            runtime.ledger.charge('predicts_attempted');runtime.ledger.charge('views_charged',8)
            wall=time.perf_counter();cpu=time.process_time();begin=t.cuda.Event(enable_timing=True);end=t.cuda.Event(enable_timing=True);begin.record()
            try:
                with t.inference_mode():pred=np.asarray(self.est.predict(features(query),output_type='mean'))
                end.record();t.cuda.synchronize();runtime.ledger.charge('predicts_returned')
            finally:self.est._batch_forward=original_batch;runtime.weight._inference_forward=original_forward
            scaled=np.concatenate(parts,axis=0);raw=self.est.y_scaler_.inverse_transform(scaled.reshape(-1,1)).reshape(8,len(query))
            assert scaled.shape==(8,len(query)) and sum(v['batch'] for v in observations)==8
            assert all(v['dtype']=='torch.float32' and not v['grad'] and not v['amp'] for v in observations)
            assert np.isfinite(pred).all() and np.allclose(raw.mean(axis=0),pred,atol=1e-5,rtol=1e-5)
            assert np.array_equal(before[0],self.est.y_scaler_.mean_) and np.array_equal(before[1],self.est.y_scaler_.scale_)
            np.savez_compressed(destination/f'{start//256:04d}.npz',codes=query,candidate_id=ids[start:start+256],prediction=pred,raw_views=raw,scaled_views=scaled)
            write(destination/f'{start//256:04d}_cost.json',{'wall_seconds':time.perf_counter()-wall,'CPU_seconds':time.process_time()-cpu,
                  'CUDA_ms':float(begin.elapsed_time(end)),'rows':len(query),'views':8,'observations':observations,
                  'peak_torch_allocated_GiB':t.cuda.max_memory_allocated()/2**30,'peak_torch_reserved_GiB':t.cuda.max_memory_reserved()/2**30})
            runtime.ledger.charge('predicts_completed');runtime.ledger.charge('views_completed',8);result.extend(pred.tolist())
        prediction=np.asarray(result,dtype=np.float64)[inverse]
        self.cache.append((code_array.copy(),np.asarray(ids).copy(),prediction.copy(),name))
        return prediction
