"""Native regressors with transparent saved-array instrumentation."""
import copy,time,types
import numpy as np
from .common import ROOT,read,write,plain
from .state_record import freeze,differences,save_snapshot,capture_pfn,classify_changes,attach_validation_aliases

def parameter_record(models):
    return [{'name':str(i)+'.'+name,'version':p._version,'dtype':str(p.dtype),'shape':list(p.shape),'first':float(p.detach().flatten()[0].cpu()),'last':float(p.detach().flatten()[-1].cpu())} for i,m in enumerate(models) for name,p in m.named_parameters() if p.numel()]

def numeric_attrs(obj):
    return {k:(v.copy() if isinstance(v,np.ndarray) else v) for k,v in vars(obj).items() if k.endswith('_') and (v is None or isinstance(v,(bool,int,float,str,np.number,np.ndarray)))}

class PFN:
    def __init__(self,plan,flow,seed,folder):
        import torch
        import tabpfn,importlib.metadata as md
        from tabpfn import TabPFNRegressor
        from tabpfn.constants import ModelVersion
        assert md.version('tabpfn')=='9.0.0'
        self.t=torch;self.flow=flow;self.folder=folder;self.timings={};self.hooks=[];self.forward_observations=[]
        torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        torch.cuda.set_per_process_memory_fraction(28*2**30/torch.cuda.get_device_properties(0).total_memory)
        self.model=TabPFNRegressor.create_default_for_version(ModelVersion.V3_5,model_path=str(ROOT/plan['TabPFN']['weight_path']),n_estimators=8,inference_precision=torch.float32,fit_mode='fit_preprocessors',tuning_config=None,random_state=int(seed),categorical_features_indices=[] if flow=='P' else list(range(12)),inference_config={'MIN_UNIQUE_FOR_NUMERICAL_FEATURES':0} if flow=='P' else None,device='cuda:0',n_preprocessing_jobs=1,show_progress_bar=False)
        self.source={'package':'tabpfn','version':md.version('tabpfn'),'module_file':tabpfn.__file__,'kwargs':plain(self.model.get_params())}
        original=self.model._initialize_model_variables
        def load(*a,**k):
            start=time.perf_counter();value=original(*a,**k);torch.cuda.synchronize();self.timings['weight_initialize_seconds']=time.perf_counter()-start;self.initial_parameters=parameter_record(self.model.models_);return value
        self.model._initialize_model_variables=load
        original_pre=self.model._initialize_dataset_preprocessing
        def preprocessing(*a,**k):
            start=time.perf_counter();value=original_pre(*a,**k);self.validated_y=np.asarray(value[2]).copy();self.timings['input_and_dataset_preprocessing_seconds']=time.perf_counter()-start;return value
        self.model._initialize_dataset_preprocessing=preprocessing
    def fit(self,x,y):
        from tabpfn.preprocessing.datamodel import FeatureModality
        start=time.perf_counter();self.model.fit(x,y);self.on_context_return();self.t.cuda.synchronize();self.timings['fit_including_load_preprocess_context_seconds']=time.perf_counter()-start
        m=self.model;cats=m.inferred_feature_schema_.indices_for(FeatureModality.CATEGORICAL)
        encoder=m.ordinal_encoder_.named_transformers_.get('encoder');categories=getattr(encoder,'categories_',None)
        actual={'ordinal_categories':None if categories is None else [v.tolist() for v in categories],'native_fit_returned':True,'flow':self.flow,'categorical_indices':cats,'schema':plain(m.inferred_feature_schema_),'expanded_inference_config':plain(m.inference_config_),'n_estimators':m.n_estimators_,'forced_dtype':str(m.forced_inference_dtype_),'use_autocast':m.use_autocast_,'target_mean':m.y_train_mean_,'target_scale':m.y_train_std_,'validated_target_dtype':str(self.validated_y.dtype),'expected_target_mean':float(self.validated_y.mean()),'expected_target_scale':float(self.validated_y.std())+1e-20,'ensemble_temperature':getattr(m,'ensemble_softmax_temperature_',1.0),'average_before_softmax':m.average_before_softmax,'fit_mode':m.fit_mode,'tuning_config':plain(m.tuning_config),'ensemble_configs':plain(m.ensemble_configs_),'source':self.source}
        write(self.folder/'fitted_contract_actual.json',actual)
        np.savez_compressed(self.folder/'validated_training_y.npz',y=self.validated_y)
        assert cats==([] if self.flow=='P' else list(range(12)))
        assert m.n_estimators_==8 and m.forced_inference_dtype_==self.t.float32 and not m.use_autocast_
        assert m.fit_mode=='fit_preprocessors' and m.tuning_config is None and not m.average_before_softmax and getattr(m,'ensemble_softmax_temperature_',1.)==1.
        assert np.isclose(m.y_train_mean_,float(self.validated_y.mean()),atol=1e-12,rtol=1e-12) and np.isclose(m.y_train_std_,float(self.validated_y.std())+1e-20,atol=1e-12,rtol=1e-12)
        if self.flow=='P':assert m.inference_config_.MIN_UNIQUE_FOR_NUMERICAL_FEATURES==0
        self.original_versions=[(name,p._version) for mod in m.models_ for name,p in mod.named_parameters()]
        self.install_state_tracing()
        def pre_hook(module,args,kwargs):
            floats=[]
            def collect(v):
                if isinstance(v,self.t.Tensor) and v.is_floating_point():floats.append(str(v.dtype))
                elif isinstance(v,dict):
                    for x in v.values():collect(x)
                elif isinstance(v,(list,tuple)):
                    for x in v:collect(x)
            collect(args);collect(kwargs);self.forward_observations.append({'float_input_dtypes':sorted(set(floats)),'grad_enabled':self.t.is_grad_enabled(),'autocast_enabled':self.t.is_autocast_enabled('cuda')})
        for mod in m.models_:self.hooks.append(mod.register_forward_pre_hook(pre_hook,with_kwargs=True))
        return self
    def install_state_tracing(self):
        self.validation_events=[];self.gpu_fit_events=[];self.gpu_baselines={};self.trace_restorations=[]
        for i,member in enumerate(self.model.executor_.ensemble_members):
            for j,(step,_) in enumerate(member.cpu_preprocessor.steps):
                original=step._validate_added_data
                def validation(*args,_original=original,_i=i,_j=j,_class=type(step).__name__,**kwargs):
                    added=kwargs.get('X_added');modality=kwargs.get('modality_added')
                    self.validation_events.append({'event_id':len(self.validation_events),'member':_i,'step':_j,'class':_class,'added_columns':None if added is None else list(added.shape),'modality_added':None if modality is None else str(modality),'source':'PreprocessingStep._validate_added_data'})
                    return _original(*args,**kwargs)
                step._validate_added_data=validation;self.trace_restorations.append((step,'_validate_added_data',original))
            gpu=member.gpu_preprocessor
            if gpu is None:continue
            for j,(step,_) in enumerate(gpu.steps):
                original=step._fit
                def fit_trace(x,_original=original,_i=i,_j=j,_n=len(member.X_train),_class=type(step).__name__):
                    inp=freeze(x);value=_original(x);cache=freeze(value);key=f'{_i}:{_j}'
                    item={'member':_i,'step':_j,'class':_class,'input':inp,'fitted_statistics':cache,'rows':int(x.shape[0]),'expected_training_rows':_n,'source':'torch/pipeline_interface.py:47-48; x_cols_selected[:num_train_rows]'}
                    if key not in self.gpu_baselines:self.gpu_baselines[key]={'input':inp,'fitted_statistics':cache}
                    item['differences_from_training_baseline']=differences(self.gpu_baselines[key],{'input':inp,'fitted_statistics':cache})
                    self.gpu_fit_events.append(item)
                    return value
                step._fit=fit_trace;self.trace_restorations.append((step,'_fit',original))
        # Root pipeline receives the actual training prefix, with no query labels.
        import tabpfn.inference as native
        self.original_gpu_dispatch=native._maybe_run_gpu_preprocessing
        self.gpu_dispatch_events=[]
        def dispatch(x,*args,**kwargs):
            n=kwargs.get('num_train_rows');gpu=kwargs.get('gpu_preprocessor');schema=kwargs.get('feature_schema')
            if gpu is not None:
                members=[(i,v) for i,v in enumerate(self.model.executor_.ensemble_members) if v.gpu_preprocessor is gpu];assert len(members)==1
                i,member=members[0];prefix=freeze(x[:n]);expected=np.asarray(member.X_train).astype(prefix.dtype)
                if prefix.ndim==3:expected=expected[:,None,:]
                self.gpu_dispatch_events.append({'member':i,'num_train_rows':n,'actual_total_rows':int(x.shape[0]),'training_prefix_matches_cached_X':bool(np.array_equal(prefix,expected,equal_nan=True)),'query_labels_passed':False,'source':'inference.py:781-801,1324-1357'})
            return self.original_gpu_dispatch(x,*args,**kwargs)
        native._maybe_run_gpu_preprocessing=dispatch

    def snapshot(self):
        start=time.perf_counter();value=capture_pfn(self.model);self.timings['state_capture_seconds']=self.timings.get('state_capture_seconds',0)+time.perf_counter()-start;return value
    def predict(self,x,folder):
        import tabpfn.regressor as reg
        m=self.model;t=self.t;folder.mkdir();before=self.snapshot();save_snapshot(folder,'state_before',before);views=[];prob_sum=None;aggregate={};observations_start=len(self.forward_observations);validation_start=len(self.validation_events);gpu_start=len(self.gpu_fit_events);dispatch_start=len(self.gpu_dispatch_events)
        borders=m.raw_space_bardist_.borders.detach().cpu().numpy();widths=np.diff(borders);means=(borders[:-1]+widths/2).copy()
        left=m.raw_space_bardist_.halfnormal_with_p_weight_before(m.raw_space_bardist_.bucket_widths[0]).mean
        right=m.raw_space_bardist_.halfnormal_with_p_weight_before(m.raw_space_bardist_.bucket_widths[-1]).mean
        means[0]=float(m.raw_space_bardist_.borders[1]-left);means[-1]=float(m.raw_space_bardist_.borders[-2]+right)
        original=reg.translate_probs_across_borders;original_agg=m._compute_aggregated_logits
        def translated(*a,**k):
            nonlocal prob_sum
            value=original(*a,**k);raw=value.detach().cpu().numpy();views.append(raw@means);prob_sum=raw.astype(np.float64) if prob_sum is None else prob_sum+raw;return value
        def aggregated(*a,**k):
            result=original_agg(*a,**k);aggregate['logits']=result.detach().cpu().numpy();return result
        reg.translate_probs_across_borders=translated;m._compute_aggregated_logits=aggregated
        try:
            with t.inference_mode():pred=np.asarray(m.predict(x,output_type='mean'))
            t.cuda.synchronize();self.on_native_return()
        finally:reg.translate_probs_across_borders=original;m._compute_aggregated_logits=original_agg
        np.savez_compressed(folder/'prediction.npz',prediction=pred,view_means=np.asarray(views),aggregate_logits=aggregate['logits'],mean_bucket_probabilities=prob_sum/len(views),raw_borders=borders,bucket_means=means)
        after=self.snapshot();save_snapshot(folder,'state_after',after);changes=differences(before,after);events=attach_validation_aliases(self.model,self.validation_events[validation_start:]);state_check=classify_changes(before,after,changes,events,self.gpu_dispatch_events[dispatch_start:]);save_snapshot(folder,'state_differences',state_check);save_snapshot(folder,'GPU_training_fits',self.gpu_fit_events[gpu_start:]);write(folder/'CPU_validation_events.json',events);write(folder/'GPU_training_prefix_provenance.json',self.gpu_dispatch_events[dispatch_start:]);gpu_valid=len(self.gpu_dispatch_events[dispatch_start:])==8 and bool(self.gpu_fit_events[gpu_start:]) and all(e['rows']==e['expected_training_rows'] and not e['differences_from_training_baseline'] for e in self.gpu_fit_events[gpu_start:]) and all(e['training_prefix_matches_cached_X'] and not e['query_labels_passed'] for e in self.gpu_dispatch_events[dispatch_start:]);same=state_check['training_state_isolated'] and gpu_valid
        obs=self.forward_observations[observations_start:];write(folder/'forward_precision_actual.json',{'observations':obs,'parameter_dtypes':sorted({str(p.dtype) for mod in m.models_ for p in mod.parameters()}),'queries':len(x),'views':len(views),'training_snapshot_unchanged':len(changes)==0,'training_state_isolated':same,'all_state_difference_count':len(changes),'explained_execution_metadata_count':len(state_check['explained_execution_metadata']),'GPU_training_prefix_and_statistics_valid':gpu_valid})
        assert len(views)==8 and pred.shape==(len(x),) and np.isfinite(pred).all() and same
        assert all(not row['autocast_enabled'] and not row['grad_enabled'] and all(d=='torch.float32' for d in row['float_input_dtypes']) for row in obs)
        assert all(p.grad is None for mod in m.models_ for p in mod.parameters())
        assert np.allclose(np.asarray(views).mean(0),pred,atol=1e-5,rtol=1e-5)
        assert np.allclose((prob_sum/8)@means,pred,atol=1e-5,rtol=1e-5)
        return pred
    def close(self):
        self.cleanup()
        final=parameter_record(self.model.models_);write(self.folder/'weight_no_update.json',{'initial_after_load':self.initial_parameters,'final':final,'gradients_all_none':all(p.grad is None for m in self.model.models_ for p in m.parameters()),'optimizer_calls':0,'same_parameter_values_and_versions':self.initial_parameters==final,'sampled_parameter_values_unchanged':[{k:v for k,v in row.items() if k!='version'} for row in self.initial_parameters]==[{k:v for k,v in row.items() if k!='version'} for row in final]})
        assert [{k:v for k,v in row.items() if k!='version'} for row in self.initial_parameters]==[{k:v for k,v in row.items() if k!='version'} for row in final]
        write(self.folder/'native_speed_metrics.json',plain(self.model.executor_._speed_metrics))

    def cleanup(self):
        for hook in self.hooks:hook.remove()
        self.hooks=[]
        for obj,key,value in getattr(self,'trace_restorations',[]):setattr(obj,key,value)
        self.trace_restorations=[]
        if hasattr(self,'original_gpu_dispatch'):
            import tabpfn.inference as native
            native._maybe_run_gpu_preprocessing=self.original_gpu_dispatch

class ICL:
    def __init__(self,plan,flow,seed,folder):
        from scripts.reproduction.tabicl_label_coverage_20261027.worker import Runtime
        self.folder=folder;self.seed=seed;self.runtime=Runtime(plan['TabICL']);self.t=self.runtime.torch;self.timings=dict(self.runtime.startup);self.forward_observations=[]
        self.model=self.runtime.cls(**self.runtime.kwargs(seed));self.model.model_=self.runtime.model;self.model.model_config_=self.runtime.model_config;self.model.model_path_=self.runtime.model_path;self.model._load_model=lambda:None
        self.initial_parameters=parameter_record([self.model.model_])
    def fit(self,x,y):
        start=time.perf_counter();self.model.fit(x,y);self.on_context_return();self.t.cuda.synchronize();self.timings['fit_preprocess_context_seconds']=time.perf_counter()-start
        expected=np.asarray(y,dtype=np.float32).astype(float)
        actual={'target_mean':self.model.y_scaler_.mean_.tolist(),'target_scale':self.model.y_scaler_.scale_.tolist(),'expected_mean':float(expected.mean()),'expected_scale':float(expected.std()),'kwargs':plain(self.runtime.kwargs(self.seed)),'input_width':x.shape[1],'processed_width':self.model.ensemble_generator_.X_.shape[1]}
        write(self.folder/'fitted_contract_actual.json',actual)
        assert np.allclose(actual['target_mean'],[expected.mean()],atol=1e-12,rtol=1e-12) and np.allclose(actual['target_scale'],[expected.std()],atol=1e-12,rtol=1e-12)
        return self
    def snapshot(self):
        m=self.model;return {'mean':m.y_scaler_.mean_.tolist(),'scale':m.y_scaler_.scale_.tolist(),'encoder':numeric_attrs(m.X_encoder_),'X_train':m.ensemble_generator_.X_.copy(),'preprocessors':[numeric_attrs(v) for v in m.ensemble_generator_.preprocessors_.values()]}
    def predict(self,x,folder):
        before=self.snapshot();rec=self.runtime.Recorder(self.model)
        try:
            with self.t.inference_mode():pred,parts=rec.predict(x,capture=True)
            self.t.cuda.synchronize();self.on_native_return()
        finally:rec.close()
        folder.mkdir();np.savez_compressed(folder/'prediction.npz',prediction=pred,raw_views=parts['raw'],scaled_views=parts['scaled'],target_mean=self.model.y_scaler_.mean_,target_scale=self.model.y_scaler_.scale_)
        same=compare_snapshots(before,self.snapshot());write(folder/'forward_precision_actual.json',{'views':8,'inference_mode':True,'AMP':False,'FP32':True,'training_snapshot_unchanged':same});assert same
        return pred
    def close(self):
        final=parameter_record([self.model.model_]);write(self.folder/'weight_no_update.json',{'same_parameter_values_and_versions':final==self.initial_parameters,'optimizer_calls':0});assert [{k:v for k,v in row.items() if k!='version'} for row in final]==[{k:v for k,v in row.items() if k!='version'} for row in self.initial_parameters]

def compare_snapshots(a,b):
    if isinstance(a,np.ndarray):return isinstance(b,np.ndarray) and np.array_equal(a,b,equal_nan=True)
    if isinstance(a,dict):return a.keys()==b.keys() and all(compare_snapshots(a[k],b[k]) for k in a)
    if isinstance(a,list):return len(a)==len(b) and all(compare_snapshots(x,y) for x,y in zip(a,b))
    return a==b
