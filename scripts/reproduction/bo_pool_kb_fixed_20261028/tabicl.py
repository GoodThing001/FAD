"""Existing fixed TabICL runtime with explicit known-label contexts."""
import copy,pickle,time
import numpy as np
from scripts.reproduction.tabicl_label_coverage_20261027.worker import Runtime as FixedRuntime
from .common import seed32,write

class Runtime(FixedRuntime):
    def context(self,x_known,y_known,known,seed,folder,ledger):
        t=self.torch;ledger.add('tabicl_contexts_attempted');started_unix=time.time();start=time.perf_counter();cpu=time.process_time();event0=t.cuda.Event(enable_timing=True);event1=t.cuda.Event(enable_timing=True);event0.record()
        model=self.cls(**self.kwargs(seed32(seed,20)));model.model_=self.model
        model.model_config_=self.model_config;model.model_path_=self.model_path;model._load_model=lambda:None
        model.fit(x_known,y_known);event1.record();t.cuda.synchronize();ledger.add('tabicl_contexts_completed')
        mean=model.y_scaler_.mean_.copy();scale=model.y_scaler_.scale_.copy()
        target=np.asarray(y_known,dtype=np.float32).astype(float)
        assert np.allclose(mean,[target.mean()],atol=1e-12,rtol=1e-12)
        assert np.allclose(scale,[target.std() if target.std()!=0 else 1.],atol=1e-12,rtol=1e-12)
        folder.mkdir(parents=True,exist_ok=False)
        gen=model.ensemble_generator_;preprocessors=copy.deepcopy(gen.preprocessors_)
        for obj in preprocessors.values():obj.__dict__.pop('X_transformed_',None)
        with (folder/'preprocessing.pkl').open('xb') as stream:
            pickle.dump({'X_encoder':model.X_encoder_,'preprocessors':preprocessors,'y_scaler':model.y_scaler_,
              'unique_filter':gen.unique_filter_,'feature_shuffles':gen.feature_shuffles_},stream)
        np.savez_compressed(folder/'training.npz',X=x_known,y=y_known,known=known,mean=mean,scale=scale)
        cost={'started_unix':started_unix,'finished_unix':time.time(),'CUDA_event_elapsed_ms':float(event0.elapsed_time(event1)),'wall_seconds':time.perf_counter()-start,'CPU_seconds':time.process_time()-cpu,'views_configured':8}
        write(folder/'cost.json',cost);ledger.event('TabICL_context',folder,cost);return model,cost

    def predict(self,model,x_query,folder,ledger):
        ledger.add('tabicl_predictions_attempted');ledger.add('tabicl_views_charged',8)
        t=self.torch;started_unix=time.time();start=time.perf_counter();cpu=time.process_time();event0=t.cuda.Event(enable_timing=True);event1=t.cuda.Event(enable_timing=True);event0.record()
        mean=model.y_scaler_.mean_.copy();scale=model.y_scaler_.scale_.copy();recorder=self.Recorder(model)
        try:
            with t.inference_mode():prediction,parts=recorder.predict(x_query,capture=True)
            event1.record();t.cuda.synchronize()
        finally:recorder.close()
        assert np.array_equal(mean,model.y_scaler_.mean_) and np.array_equal(scale,model.y_scaler_.scale_)
        folder.mkdir(parents=True,exist_ok=False)
        np.savez_compressed(folder/'predictions.npz',prediction=prediction,raw_views=parts['raw'])
        cost={'started_unix':started_unix,'finished_unix':time.time(),'CUDA_event_elapsed_ms':float(event0.elapsed_time(event1)),'wall_seconds':time.perf_counter()-start,'CPU_seconds':time.process_time()-cpu,'views':8}
        write(folder/'cost.json',cost);ledger.add('tabicl_predictions_completed');ledger.add('tabicl_views_completed',8)
        ledger.event('TabICL_predict',folder,cost);return prediction,cost
