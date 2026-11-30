"""Native P12 adaptation with explicit training-only selection and full D context."""
import gc,random,time
from pathlib import Path
import numpy as np
from . import native_worker as w
from .formal_fixed import derived,split,write


def adapt(runtime,frame,P,train,test,seed,phase,folder,plan):
    import tabicl._finetune.base as base
    import tabicl._finetune.data as data
    from tabicl import FinetunedTabICLRegressor
    torch=runtime.torch;folder=Path(folder);folder.mkdir(parents=True,exist_ok=False)
    groups=frame.Sequence.str[114:119].to_numpy();f,v=split(train,groups,derived(seed,200),phase,.1)
    y=frame.gbsa.to_numpy(float);z={'X':P,'y':y,'D':train,'F':f,'V':v,'Q':test}
    write(folder/'indices.json',{'D':train.tolist(),'F':f.tolist(),'V':v.tolist(),'Q':test.tolist(),'phase':phase,'seed':seed})
    native=dict(plan['native_kwargs'],random_state=int(seed),epochs=30,save_interval=0)
    cap={'native_finetunes':1,'optimizer_updates':30,'internal_contexts':31,'internal_predicts':31,
         'wrapper_F_contexts':1,'D_contexts':1,'external_predicts':1,'logical_prediction_views':70}
    p=dict(plan,native_kwargs=native,seed_mapping={'training_deployment':{'derived_uint32':int(seed)}})
    ledger={'attempts':{k:0 for k in cap},'completed':{k:0 for k in cap}}
    write(folder/'call_ledger.json',ledger)
    def reserve(key,count=1):
        if time.time()>plan['model_phase_deadline_unix']:raise TimeoutError('24h_model_phase_boundary')
        assert ledger['attempts'][key]+count<=cap[key],key
        ledger['attempts'][key]+=count;write(folder/'call_ledger.json',ledger)
    def complete(key,count=1):
        ledger['completed'][key]+=count;write(folder/'call_ledger.json',ledger)
    original=(runtime.cls.fit,runtime.cls.predict,base.AdamW,base.clip_grad_norm_,data._build_meta_batch,data._split_ctx_query)
    original_setup=w.setup
    def setup():
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        return torch,runtime.cls,FinetunedTabICLRegressor
    w.OUT=folder;w.plan=lambda:p;w.inputs=lambda:z;w.reserve=reserve;w.complete=complete;w.write=write;w.setup=setup
    started=time.perf_counter()
    try:w.finetune(1)
    finally:
        runtime.cls.fit,runtime.cls.predict,base.AdamW,base.clip_grad_norm_,data._build_meta_batch,data._split_ctx_query=original
        w.setup=original_setup
    gc.collect();torch.cuda.empty_cache()
    checkpoint=folder/'fit1/best.ckpt';params=runtime.kwargs(seed);params['model_path']=str(checkpoint)
    est=runtime.cls(**params);reserve('D_contexts');t=time.perf_counter();est.fit(P[train],y[train]);torch.cuda.synchronize();context_seconds=time.perf_counter()-t
    w.check_target_statistics(est,y[train],folder/'full_D_statistics.npz');complete('D_contexts')
    pred,cost=w.tracked_prediction(est,P[test],'external_predicts',8,folder/'outer_prediction.npz')
    est.save(folder/'full_D_fitted.pkl',save_model_weights=True,save_training_data=True,save_kv_cache=False)
    views=np.load(folder/'outer_prediction.npz')['raw_views']
    write(folder/'complete.json',{'status':'COMPLETE_NATIVE_P12_OUTER','wall_seconds':time.perf_counter()-started,
          'full_D_context_seconds':context_seconds,'prediction_seconds':cost['wall_seconds'],'ledger':ledger,
          'saved_optimizer_role':'inference checkpoint only; not certified for exact optimizer resume'})
    del est;gc.collect();torch.cuda.empty_cache()
    return pred,views,{'native_fit_and_deployment_seconds':time.perf_counter()-started,'context_seconds':context_seconds,
                       'prediction_seconds':cost['wall_seconds'],'views':8}
