"""One fresh regression context per process; all predictions are charged."""
import argparse,os,time,resource,traceback,sys
from pathlib import Path
import numpy as np
import pandas as pd
from .common import ROOT,CFG,OUT,read,write,Ledger,metrics,representations

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--action',required=True);a=ap.parse_args();spec=read(OUT/'action_schedule.json')[a.action]
    folder=OUT/'actions'/a.action;folder.mkdir(parents=True,exist_ok=False);plan=read(CFG/'frozen_plan.json');ledger=Ledger(a.action);start=time.perf_counter();cpu=time.process_time();components={};adapter=None
    write(folder/'action.json',spec)
    try:
        begin=time.perf_counter()
        if spec['stage']=='synthetic':
            z=np.load(OUT/'synthetic_inputs.npz');train=z['train'];test=z['query'];codes=z['codes'];y=z['labels'];ids=np.array([f'synthetic_{i:04d}' for i in range(2004)])
            x=z['C12'] if spec['flow']=='C' else z['P12'];changed_codes=z['changed_codes'];changed=np.array(list('ACGU'))[changed_codes] if spec['flow']=='C' else np.eye(4,dtype=np.float32)[changed_codes].reshape(401,48)
        else:
            data=pd.read_csv(ROOT/plan['data_path']);y=data.gbsa.to_numpy(float);ids=data.candidate_id.to_numpy(dtype=str)
            split=next(s for s in read(CFG/'shared_outer_splits.json') if s['seed']==spec['seed']);train=np.array(split['train']);test=np.array(split['test']);codes,p12,c12=representations(data.Sequence,plan['positions_1based']);x=c12 if spec['flow']=='C' else p12
            if spec['stage']=='cold' and spec['query_rows']==1:test=test[:1]
        components['data_read_and_encoding_seconds']=time.perf_counter()-begin
        np.savez_compressed(folder/'input_indices_and_truth.npz',train=train,test=test,training_y=y[train],truth=y[test],candidate_id=ids[test],train_codes=codes[train],test_codes=codes[test])
        np.savez_compressed(folder/'training_input.npz',X=x[train],y=y[train],train=train)
        from .adapters import PFN,ICL
        begin=time.perf_counter();adapter=(ICL if spec['flow']=='T' else PFN)(plan,spec['flow'],spec['model_uint32'],folder);components['adapter_constructor_seconds']=time.perf_counter()-begin
        import random
        random.seed(spec['model_uint32']);np.random.seed(spec['model_uint32']);adapter.t.manual_seed(spec['model_uint32']);adapter.t.cuda.manual_seed_all(spec['model_uint32'])
        ledger.add('contexts_attempted');begin=time.perf_counter();adapter.fit(x[train],y[train]);components['fit_seconds']=time.perf_counter()-begin;ledger.add('contexts_completed')
        variants=[('original',x[test])] if spec['stage']!='synthetic' else [('original',x[test]),('single',x[test[:1]]),('changed',changed)]
        predictions={};per_predict=[]
        for kind,query in variants:
            ledger.add('predicts_attempted');ledger.add('logical_views_charged',8);begin=time.perf_counter();cput=time.process_time();t=adapter.t;e0=t.cuda.Event(enable_timing=True);e1=t.cuda.Event(enable_timing=True);e0.record()
            pred=adapter.predict(query,folder/kind);e1.record();t.cuda.synchronize();elapsed=time.perf_counter()-begin;ledger.add('predicts_completed');ledger.add('logical_views_completed',8)
            predictions[kind]=pred;per_predict.append({'kind':kind,'query_rows':len(query),'wall_seconds':elapsed,'CPU_seconds':time.process_time()-cput,'CUDA_event_ms':float(e0.elapsed_time(e1))})
        adapter.close();components['native_nested_components']=adapter.timings
        if spec['stage']=='synthetic':
            delta=float(np.max(abs(predictions['single']-predictions['original'][:1])))
            write(folder/'synthetic_comparison.json',{'single_vs_batch_absolute_difference':delta,'single_vs_batch_relative_difference':delta/max(abs(float(predictions['original'][0])),1e-12),'not_a_performance_score':True,'training_statistics_unchanged':True,'interpretation':'same native frozen context, observed query-size effect; no configuration selected from this difference'})
        else:write(folder/'metrics.json',{'action':a.action,'stage':spec['stage'],'phase':spec['phase'],'seed':spec['seed'],'flow':spec['flow'],'train_rows':len(train),'test_rows':len(test),**metrics(y[test],predictions['original'],ids[test])} if len(test)>1 else {'action':a.action,'query_rows':1,'scientific_metrics_not_used':True})
        write(folder/'component_costs.json',{'wall_seconds':time.perf_counter()-start,'CPU_component_seconds':time.process_time()-cpu,'components':components,'predictions':per_predict,'nested_component_warning':'native adapter timers are nested, not additive to fit/constructor/process totals','additional_model_calls':0})
        write(folder/'COMPLETE.json',{'status':'COMPLETE_ACTION','contexts':1,'predicts':len(variants),'views':8*len(variants)})
    except BaseException as e:
        write(folder/'FAILED.json',{'reason':repr(e),'traceback':traceback.format_exc(),'components':components,'calls':ledger.counts});raise
    finally:
        r=resource.getrusage(resource.RUSAGE_SELF);v={'CPU_user_seconds':r.ru_utime,'CPU_system_seconds':r.ru_stime,'full_process_CPU_until_final_receipt_seconds':r.ru_utime+r.ru_stime,'peak_RSS_GiB':r.ru_maxrss/2**20,'worker_body_wall_seconds':time.perf_counter()-start,'failed':not (folder/'COMPLETE.json').exists()}
        if adapter is not None:
            v['Torch_peak_allocated_GiB']=adapter.t.cuda.max_memory_allocated()/2**30;v['Torch_peak_reserved_GiB']=adapter.t.cuda.max_memory_reserved()/2**30
        write(folder/'process_resources.json',v)
if __name__=='__main__':main()
