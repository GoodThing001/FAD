"""One GPU worker per phase, with immutable per-unit predictions."""
import argparse
import gc
import importlib.metadata as metadata
import os
from pathlib import Path
import sys
import time

import numpy as np

from .protocol import (
    CFG, OUT, ROOT, FEATURES, LIMITS, PHASE_LIMITS, IDENTITY, codes, digest, features, inputs, metrics, read, write,
)
from scripts.reproduction.tabicl_round10_20261025.model import Recorder


class Ledger:
    def __init__(self, phase):
        self.phase = phase
        self.path = OUT/'call_ledger.json'
        self.counts = read(self.path) if self.path.exists() else {'total':{},'by_phase':{}}

    def charge(self, **increments):
        totals = self.counts['total']
        phase = self.counts['by_phase'].setdefault(self.phase,{})
        for key,n in increments.items():
            if key in LIMITS and totals.get(key,0)+n>LIMITS[key]:
                raise RuntimeError('task_call_cap_'+key)
        if self.phase in PHASE_LIMITS:
            for key,cap in zip(('contexts_attempted','predicts_attempted'),PHASE_LIMITS[self.phase]):
                if phase.get(key,0)+increments.get(key,0)>cap:
                    raise RuntimeError('phase_call_cap_'+key)
        for key,n in increments.items():
            totals[key] = totals.get(key,0)+n
            phase[key] = phase.get(key,0)+n
        write(self.path,self.counts)


def runtime_setup(plan):
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    free,total = torch.cuda.mem_get_info(0)
    budget = min(25*2**30,free-2*2**30)
    assert budget>2*2**30
    torch.cuda.set_per_process_memory_fraction(budget/total,0)
    return torch,dict(GPU=torch.cuda.get_device_name(0),allocator_limit_bytes=budget,
                      initial_free_bytes=free,total_bytes=total,torch=torch.__version__,
                      cuda=torch.version.cuda,BLAS_threads=1)


class TabICL:
    def __init__(self, plan, torch):
        self.t = torch
        self.spec = plan['TabICL']
        sys.path.insert(0,str(IDENTITY/self.spec['source_path']/'src'))
        from tabicl import TabICLRegressor
        from tabicl.__about__ import __version__
        assert __version__=='2.2.0'
        assert all(metadata.version(k)==v for k,v in self.spec['numeric_environment'].items())
        self.cls = TabICLRegressor
        self.path = IDENTITY/self.spec['weight_path']
        assert digest(self.path)==self.spec['weight_sha256']
        provenance=read(ROOT/'configs/experiments/real_label_gain_20261109/source_identity.json')
        for path, expected in provenance['files'].items():
            assert digest(IDENTITY/path)==expected,'pinned_TabICL_source'
        started=time.perf_counter()
        model = self.estimator(0)
        model._resolve_device()
        model._load_model()
        torch.cuda.synchronize()
        self.weight = model.model_.eval()
        self.config = model.model_config_
        self.path = model.model_path_
        assert all(p.dtype==torch.float32 for p in self.weight.parameters())
        self.versions = [p._version for p in self.weight.parameters()]
        self.startup = dict(weight_load_seconds=time.perf_counter()-started,weight=str(self.path),
                            source_commit=self.spec['source_commit'])

    def estimator(self,seed):
        return self.cls(**self.spec['inference_kwargs'],n_estimators=8,
                        norm_methods=['none','power'],feat_shuffle_method='latin',outlier_threshold=4.,
                        allow_auto_download=False,checkpoint_version='tabicl-regressor-v2-20260212.ckpt',
                        device='cuda:0',random_state=seed,verbose=False,model_path=str(self.path))

    def fit(self,x,y,seed):
        self.model = self.estimator(seed)
        self.model.model_ = self.weight
        self.model.model_config_ = self.config
        self.model.model_path_ = self.path
        self.model._load_model = lambda: None
        self.model.fit(x,y)
        stats = self.model.y_scaler_
        target = y.astype(np.float32).astype(float)
        assert np.allclose(stats.mean_,[target.mean()],atol=1e-12,rtol=1e-12)
        assert np.allclose(stats.scale_,[target.std() or 1.],atol=1e-12,rtol=1e-12)
        self.statistics = dict(mean=stats.mean_.tolist(),scale=stats.scale_.tolist(),
                               active_width=self.model.ensemble_generator_.X_.shape[1])

    def predict(self,x):
        stats = self.model.y_scaler_
        recorder = Recorder(self.model)
        try:
            pred,parts = recorder.predict(x,capture=True)
        finally:
            recorder.close()
        assert np.array_equal(stats.mean_,self.statistics['mean'])
        assert np.array_equal(stats.scale_,self.statistics['scale'])
        assert self.versions==[p._version for p in self.weight.parameters()]
        assert all(p.grad is None for p in self.weight.parameters())
        return pred,parts['raw']

    def cleanup(self):
        self.model = None


class TabPFN:
    def __init__(self,plan,torch):
        self.t = torch
        self.spec = plan['TabPFN']
        assert metadata.version('tabpfn')==self.spec['package_version']
        self.path = IDENTITY/self.spec['weight_path']
        assert digest(self.path)==self.spec['weight_sha256']
        source=IDENTITY/self.spec['source_path']/'src'
        assert (source/'tabpfn/regressor.py').is_file()
        sys.path.insert(0,str(source))
        self.startup = dict(weight_load_seconds=None,weight=str(self.path),
                            source_commit=self.spec['software_commit'])

    def fit(self,x,y,seed):
        from tabpfn import TabPFNRegressor
        from tabpfn.constants import ModelVersion
        from tabpfn.preprocessing.datamodel import FeatureModality
        self.model = TabPFNRegressor.create_default_for_version(
            ModelVersion.V3_5,model_path=str(self.path),n_estimators=8,
            inference_precision=self.t.float32,fit_mode='fit_preprocessors',tuning_config=None,
            random_state=seed,categorical_features_indices=list(range(12)),
            device='cuda:0',n_preprocessing_jobs=1,show_progress_bar=False)
        m=self.model
        original = m._initialize_model_variables
        def initialize(*a,**k):
            started=time.perf_counter()
            result=original(*a,**k)
            self.t.cuda.synchronize()
            self.weight_initialize_seconds=time.perf_counter()-started
            return result
        m._initialize_model_variables=initialize
        m.fit(x,y)
        assert m.inferred_feature_schema_.indices_for(FeatureModality.CATEGORICAL)==list(range(12))
        assert m.n_estimators_==8 and m.forced_inference_dtype_==self.t.float32 and not m.use_autocast_
        assert m.fit_mode=='fit_preprocessors' and m.tuning_config is None
        assert not m.average_before_softmax and getattr(m,'ensemble_softmax_temperature_',1.)==1.
        encoder = m.ordinal_encoder_.named_transformers_.get('encoder')
        self.statistics = dict(mean=float(m.y_train_mean_),scale=float(m.y_train_std_),
                               categories=[v.tolist() for v in encoder.categories_],
                               weight_initialize_seconds=self.weight_initialize_seconds)
        assert all(set(col)==set(x[:,i]) for i,col in enumerate(self.statistics['categories']))

    def predict(self,x):
        import tabpfn.regressor as native
        m=self.model
        distribution=m.raw_space_bardist_
        borders=distribution.borders.detach().cpu().numpy()
        means=(borders[:-1]+np.diff(borders)/2).copy()
        means[0]=float(distribution.borders[1]-distribution.halfnormal_with_p_weight_before(distribution.bucket_widths[0]).mean)
        means[-1]=float(distribution.borders[-2]+distribution.halfnormal_with_p_weight_before(distribution.bucket_widths[-1]).mean)
        translate=native.translate_probs_across_borders
        views=[]
        def record(*a,**k):
            result=translate(*a,**k)
            views.append(result.detach().cpu().numpy()@means)
            return result
        native.translate_probs_across_borders=record
        try:
            prediction=np.asarray(m.predict(x,output_type='mean'))
        finally:
            native.translate_probs_across_borders=translate
        raw=np.asarray(views)
        assert raw.shape==(8,len(x)) and np.allclose(raw.mean(0),prediction,atol=1e-5,rtol=1e-5)
        assert float(m.y_train_mean_)==self.statistics['mean'] and float(m.y_train_std_)==self.statistics['scale']
        assert all(p.grad is None for model in m.models_ for p in model.parameters())
        return prediction,raw

    def cleanup(self):
        self.model=None
        gc.collect()
        self.t.cuda.empty_cache()


def unit_folder(spec):
    return OUT/'units'/spec['phase']/spec['task']/str(spec['split_seed'])/spec['arm']


def run_units(plan, specs, phase, family):
    _,frame,_,identities=inputs()
    assert identities==plan['input_sha256']
    ids=np.asarray([r['candidate_id'] for r in frame])
    y=np.asarray([float(r['gbsa']) for r in frame])
    code=codes(frame)
    p12=features(code)
    c12=np.array(list('ACGU'))[code] if family=='PFN' else None
    extra={}
    for path in (OUT/'sequence_features.npz',OUT/'feature_values.npz'):
        if path.exists():
            with np.load(path) as saved:
                assert np.array_equal(saved['candidate_id'],ids)
                extra.update(zip(saved['feature_ids'],saved['extra'].T))
    ledger=Ledger(phase)
    torch,resources=runtime_setup(plan)
    factory=TabPFN if family=='PFN' else TabICL
    runtime=factory(plan,torch)
    write(OUT/'resources'/f'{phase}_{family}_{os.getpid()}.json',
          dict(**resources,**runtime.startup,pid=os.getpid(),phase=phase,family=family,
               packages={k:metadata.version(k) for k in ('numpy','pandas','scipy','scikit-learn')}))
    for spec in specs:
        folder=unit_folder(spec)
        if (folder/'complete.json').exists():
            assert read(folder/'complete.json')['spec']==spec
            continue
        if folder.exists():
            raise RuntimeError('unit_already_attempted_preserve_failure:'+str(folder))
        if time.time()>=plan['deadline_unix']:
            raise RuntimeError('task_deadline')
        tr,te=(np.asarray(spec[k],dtype=int) for k in ('train','test'))
        assert len(tr)==len(set(tr)) and len(te)==len(set(te)) and not set(tr)&set(te)
        x=c12 if family=='PFN' else p12
        feat=FEATURES.get(spec.get('recipe',spec['arm']))
        if feat:
            x=np.column_stack((x,extra[feat]))
        seed=spec['model_seed']
        folder.mkdir(parents=True)
        write(folder/'attempt.json',spec)
        write(OUT/'progress.json',dict(status='RUNNING',pid=os.getpid(),family=family,
              phase=phase,task=spec['task'],split_seed=spec['split_seed'],arm=spec['arm'],
              train_rows=len(tr),query_rows=len(te),time_unix=time.time()))
        torch.cuda.reset_peak_memory_stats()
        started=time.perf_counter()
        cpu=time.process_time()
        train_y=y[tr] if phase!='preflight' else np.sin(np.arange(len(tr))*.17)
        try:
            ledger.charge(contexts_attempted=1)
            runtime.fit(x[tr],train_y,seed)
            torch.cuda.synchronize()
            context=time.perf_counter()-started
            ledger.charge(contexts_completed=1)
            pred=raw=None
            result=None
            predict_seconds=None
            cuda_ms=None
            if len(te):
                ledger.charge(predicts_attempted=1,views_charged=8)
                first=torch.cuda.Event(enable_timing=True)
                last=torch.cuda.Event(enable_timing=True)
                t0=time.perf_counter()
                first.record()
                with torch.inference_mode():
                    pred,raw=runtime.predict(x[te])
                last.record()
                torch.cuda.synchronize()
                predict_seconds=time.perf_counter()-t0
                cuda_ms=first.elapsed_time(last)
                assert pred.shape==(len(te),) and raw.shape==(8,len(te))
                assert np.isfinite(pred).all() and np.isfinite(raw).all()
                ledger.charge(predicts_completed=1,views_completed=8)
                if phase!='preflight':
                    result=metrics(y[te],pred,ids[te])
                arrays=dict(train=tr,test=te,test_ids=ids[te],prediction=pred,raw_views=raw)
                if phase!='preflight':
                    arrays['truth']=y[te]
                np.savez_compressed(folder/'predictions.npz',**arrays)
            cost=dict(context_seconds=context,predict_seconds=predict_seconds,CUDA_predict_ms=cuda_ms,
                      CPU_seconds=time.process_time()-cpu,unit_wall_seconds=time.perf_counter()-started,
                      peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                      peak_reserved_bytes=torch.cuda.max_memory_reserved(),cold_end_to_end_seconds=None)
            write(folder/'complete.json',dict(spec=spec,metrics=result,cost=cost,
                  training_statistics=runtime.statistics,views=8 if len(te) else 0))
        except BaseException as error:
            write(folder/'failure.json',dict(error=repr(error),spec=spec,
                  elapsed_seconds=time.perf_counter()-started,call_ledger=ledger.counts))
            raise
        finally:
            runtime.cleanup()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--schedule',type=Path,required=True)
    parser.add_argument('--family',choices=['ICL','PFN'],required=True)
    parser.add_argument('--phase',required=True)
    args=parser.parse_args()
    run_units(read(CFG/'protocol.json'),read(args.schedule),args.phase,args.family)


if __name__=='__main__':
    main()
