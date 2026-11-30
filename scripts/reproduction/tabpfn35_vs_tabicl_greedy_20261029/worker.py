"""One cold context, known labels only, and the scheduled label-free queries."""
import argparse,time,traceback,resource,random
import numpy as np
from .common import ROOT,CFG,OUT,read,write,Ledger
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--action',required=True);args=parser.parse_args();folder=OUT/'actions'/args.action;request=read(folder/'request.json');spec=request['spec'];plan=read(CFG/'frozen_plan.json');ledger=Ledger(args.action);initial=dict(ledger.counts);start=time.perf_counter();cpu=time.process_time();adapter=None;components={};predcost=[]
    assert not (folder/'worker_start.json').exists();write(folder/'worker_start.json',{'started_unix':time.time(),'model_contexts_requested':1,'request':request})
    try:
        ledger.add('contexts_attempted');begin=time.perf_counter();z=np.load(folder/'request_inputs.npz');x=z['train_X'];y=z['training_y'];assert len(x)==len(y)==spec['known_rows']
        # The request has no unknown-pool or holdout labels.
        assert not any(k in z.files for k in ['truth','holdout_y','pool_y','all_y'])
        np.savez_compressed(folder/'training_input.npz',X=x,y=y,indices=z['training_indices'],ids=z['training_ids'],codes=z['training_codes']);components['request_read_and_training_record_seconds']=time.perf_counter()-begin
        random.seed(spec['model_uint32']);np.random.seed(spec['model_uint32']);from .adapters import PFN,ICL
        begin=time.perf_counter();adapter=(ICL if spec['arm']=='T' else PFN)(plan,spec['arm'],spec['model_uint32'],folder);components['constructor_including_weight_load_if_native_seconds']=time.perf_counter()-begin
        adapter.on_context_return=lambda:ledger.add('contexts_returned')
        def returned():ledger.add('predicts_returned');ledger.add('logical_views_returned',8)
        adapter.on_native_return=returned;adapter.t.manual_seed(spec['model_uint32']);adapter.t.cuda.manual_seed_all(spec['model_uint32'])
        begin=time.perf_counter();adapter.fit(x,y);components['fit_seconds']=time.perf_counter()-begin;ledger.add('contexts_completed')
        for name in spec['predict_kinds']:
            query=z['query_'+name];assert len(query)==len(z['indices_'+name]);ledger.add('predicts_attempted');ledger.add('logical_views_charged',8)
            begin=time.perf_counter();cp=time.process_time();e0=adapter.t.cuda.Event(enable_timing=True);e1=adapter.t.cuda.Event(enable_timing=True);e0.record();prediction=adapter.predict(query,folder/name);e1.record();adapter.t.cuda.synchronize()
            assert prediction.shape==(len(query),) and np.isfinite(prediction).all()
            ledger.add('predicts_completed');ledger.add('logical_views_completed',8);predcost.append({'query':name,'rows':len(query),'wall_seconds':time.perf_counter()-begin,'CPU_seconds':time.process_time()-cp,'CUDA_event_ms':float(e0.elapsed_time(e1))})
        adapter.close();components['native_nested_components']=adapter.timings
        write(folder/'component_costs.json',{'components':components,'predictions':predcost,'worker_body_wall_seconds':time.perf_counter()-start,'worker_body_CPU_seconds':time.process_time()-cpu,'scope':'nested components; do not add to cold parent process cost'})
        write(folder/'COMPLETE.json',{'contexts':1,'predicts':len(predcost),'views':len(predcost)*8,'status':'COMPLETE_CONTEXT','query_interface_accepts_labels':False})
    except BaseException as exc:
        write(folder/'FAILED.json',{'reason':repr(exc),'traceback':traceback.format_exc(),'components':components,'completed_predict_costs':predcost});raise
    finally:
        if adapter is not None and hasattr(adapter,'cleanup'):adapter.cleanup()
        usage=resource.getrusage(resource.RUSAGE_SELF);value={'worker_body_wall_seconds':time.perf_counter()-start,'worker_body_CPU_seconds':time.process_time()-cpu,'self_CPU_until_receipt_seconds':usage.ru_utime+usage.ru_stime,'peak_RSS_GiB':usage.ru_maxrss/2**20}
        if adapter is not None:value.update(Torch_peak_allocated_GiB=adapter.t.cuda.max_memory_allocated()/2**30,Torch_peak_reserved_GiB=adapter.t.cuda.max_memory_reserved()/2**30)
        write(folder/'process_resources.json',value);write(folder/'local_call_ledger.json',{key:ledger.counts.get(key,0)-initial.get(key,0) for key in ['contexts_attempted','contexts_returned','contexts_completed','predicts_attempted','predicts_returned','predicts_completed','logical_views_charged','logical_views_returned','logical_views_completed']})
if __name__=='__main__':main()
