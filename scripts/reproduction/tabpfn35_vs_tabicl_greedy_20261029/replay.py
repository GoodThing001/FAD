"""A fresh arm controller reveals complete batches and rebuilds six contexts."""
import argparse,time,resource
import numpy as np,pandas as pd
from .common import ROOT,CFG,OUT,read,write,representations,metrics
from .protocol import Oracle,select_batch,diagnostics
from .execution import run_action
def request(spec,indices,labels,codes,x,ids,queries):
    began=time.perf_counter();folder=OUT/'actions'/spec['id'];folder.mkdir(parents=True,exist_ok=False)
    values={'train_X':x[indices],'training_y':np.asarray(labels),'training_indices':indices,'training_ids':ids[indices],'training_codes':codes[indices]}
    for name,(qi,qx,qcodes,qids) in queries.items():values.update({f'query_{name}':qx,f'indices_{name}':qi,f'codes_{name}':qcodes,f'ids_{name}':qids})
    assert list(queries)==spec['predict_kinds'];np.savez_compressed(folder/'request_inputs.npz',**values)
    write(folder/'request.json',{'spec':spec,'training_label_source':'initial real known plus committed and returned batches only','unknown_query_labels_in_request':False,'query_rows':{k:len(v[0]) for k,v in queries.items()},'input_preparation_seconds':time.perf_counter()-began})
    return folder
def arm_main(stage,seed,arm):
    start=time.time();cpu=time.process_time();folder=OUT/'episodes'/stage/str(seed)/arm;folder.mkdir(parents=True,exist_ok=False);plan=read(CFG/'frozen_plan.json');split=next(v for v in read(CFG/'shared_splits.json') if v['seed']==seed)
    begin=time.perf_counter();data=pd.read_csv(ROOT/plan['data_path']);codes,p12,c12=representations(data.Sequence,plan['positions_1based']);x=p12 if arm=='T' else c12;ids=data.candidate_id.to_numpy(dtype=str);truth=data.gbsa.to_numpy(float);encoding=time.perf_counter()-begin
    initial=np.array(split['initial']);pool0=np.array(split['pool']);holdout=np.array(split['holdout']);oracle=Oracle(truth,initial,pool0,holdout,ids);known=initial.copy();labels=oracle.initial_labels();remaining=pool0.copy();batch_rows=[];holdout_rows=[];actions=[];controller=[]
    schedule=read(CFG/'schedule.json')
    for index,n in enumerate(plan['known_sizes']):
        spec=next(v for v in schedule if v['id']==f'{stage}_{seed}_{arm}_{n}');queries={}
        if n<300:queries['pool']=(remaining,x[remaining],codes[remaining],ids[remaining])
        queries['holdout']=(holdout,x[holdout],codes[holdout],ids[holdout]);path=request(spec,known,labels,codes,x,ids,queries);physical=run_action(spec);actions.append(physical)
        begin=time.perf_counter();prediction=np.load(path/'holdout/prediction.npz')['prediction'];row={'stage':stage,'seed':seed,'arm':arm,'known_rows':n,'action':spec['id'],**metrics(truth[holdout],prediction,ids[holdout])};holdout_rows.append(row);write(path/'holdout_metrics.json',row);controller.append({'phase':'own_holdout_metrics_and_recording','known_rows':n,'seconds':time.perf_counter()-begin})
        if n==300:break
        before=known.copy();begin=time.perf_counter();scores=np.load(path/'pool/prediction.npz')['prediction'];chosen=remaining[select_batch(scores,ids[remaining])];ranking_seconds=time.perf_counter()-begin;batch=folder/f'batch{index+1}';begin=time.perf_counter();oracle.submit(chosen,batch);submit_seconds=time.perf_counter()-begin;begin=time.perf_counter();returned=oracle.reveal(chosen);reveal_seconds=time.perf_counter()-begin
        known=np.r_[known,chosen];labels=np.r_[labels,returned];remaining=remaining[~np.isin(remaining,chosen)];queried=np.array(oracle.queried);begin=time.perf_counter();diag=diagnostics(codes,chosen,before,initial,queried);discovery=oracle.discovery();diag_seconds=time.perf_counter()-begin
        write(batch/'selection.json',{'action':spec['id'],'known_before':before.tolist(),'remaining_before':np.load(path/'request_inputs.npz')['indices_pool'].tolist(),'chosen':chosen.tolist(),'candidate_ids':ids[chosen].tolist(),'selection_rule':'original-scale native mean ascending; exact ties by candidate_id','known_after':known.tolist(),'remaining_after':remaining.tolist(),'diagnostics':diag})
        np.savez_compressed(batch/'known_after.npz',indices=known,labels=labels)
        batch_rows.append({'stage':stage,'seed':seed,'arm':arm,'batch':index+1,'queried':len(queried),'known_rows':len(known),**discovery,**{k:v for k,v in diag.items() if k!='nearest_real_known_hamming'},'ranking_seconds':ranking_seconds,'submit_seconds':submit_seconds,'reveal_seconds':reveal_seconds,'discovery_and_coverage_seconds':diag_seconds,'selection_action':spec['id']})
        pd.DataFrame(batch_rows).to_csv(folder/'discovery_curve.csv',index=False);pd.DataFrame(holdout_rows).to_csv(folder/'native_holdout_curve.csv',index=False)
    assert len(known)==300 and len(oracle.queried)==len(set(oracle.queried))==100 and len(remaining)==1303 and len(actions)==6
    np.savez_compressed(folder/'final_labels.npz',indices=known,labels=labels,ids=ids[known],initial=initial,pool0=pool0,holdout=holdout,queried=np.array(oracle.queried),remaining=remaining)
    pd.DataFrame(holdout_rows).to_csv(folder/'native_holdout_curve.csv',index=False);pd.DataFrame(batch_rows[-1:]).to_csv(folder/'final_discovery.csv',index=False)
    write(folder/'controller_costs.json',{'input_read_and_encoding_seconds':encoding,'batch_components':[{k:r[k] for k in ['batch','ranking_seconds','submit_seconds','reveal_seconds','discovery_and_coverage_seconds']} for r in batch_rows],'holdout_metric_components':controller,'controller_body_wall_seconds_including_model_workers':time.time()-start,'controller_self_CPU_body_seconds':time.process_time()-cpu,'controller_self_peak_RSS_GiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20,'physical_worker_wall_seconds':sum(p['full_process_wall_seconds'] for p in actions),'nested_do_not_add_parent_and_child':True})
    write(folder/'COMPLETE.json',{'status':'COMPLETE_ARM','known_rows':300,'new_queries':100,'context_count':6,'predict_count':11,'final_own_holdout_action':actions[-1]['id'],'raw_initial_rows':200,'started_unix':start,'finished_unix':time.time()})
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--stage',required=True);parser.add_argument('--seed',type=int,required=True);parser.add_argument('--arm',required=True);a=parser.parse_args();arm_main(a.stage,a.seed,a.arm)
if __name__=='__main__':main()
