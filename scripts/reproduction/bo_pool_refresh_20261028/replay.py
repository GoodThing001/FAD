"""Five fixed selectors with batch-delayed true labels and temporary KB beliefs."""
import json,time
import numpy as np
import pandas as pd
from .common import ROOT,CFG,OUT,ARMS,read,write,p12,split,seed32,order,metric,checks,Ledger
from .deep import fit
from .tabicl import Runtime

def select(pool,scores,ids,count=20):return pool[order(scores,ids[pool])[:count]]

def discovery(y,p0,initial,queried,ids):
    k=int(np.ceil(len(p0)*.1));top=set(p0[order(y[p0],ids[p0])[:k]])
    return {'discovery_regret':float(y[queried].min()-y[p0].min()),
      'pool_top10_recall':len(set(queried)&top)/k,'cumulative_best_gbsa':float(y[np.r_[initial,queried]].min())}

def run_seed(seed,frame,x,codes,runtime,ledger):
    started=time.perf_counter();cpu=time.process_time();folder=OUT/'seeds'/str(seed);folder.mkdir(parents=True,exist_ok=False)
    initial,p0,holdout=split(len(frame),seed);ids=frame.candidate_id.to_numpy(dtype=str);y=frame.gbsa.to_numpy(float)
    fragment=np.array([s[114:119] for s in frame.Sequence])
    write(folder/'split.json',{'seed':seed,'initial':initial.tolist(),'P0':p0.tolist(),'holdout':holdout.tolist(),
      'holdout_candidate_ids':ids[holdout].tolist(),'top10_P0_count':int(np.ceil(.1*len(p0))),
      'split_uint32':seed32(seed,1),'random_uint32':seed32(seed,3),'validation_uint32':seed32(seed,2),
      'TabICL_uint32':seed32(seed,20)})
    emptyx=np.empty((0,48),np.float32);emptyy=np.empty(0,float)
    initial_ensemble,initial_cost=fit(x[initial],y[initial],initial,emptyx,emptyy,seed,folder/'shared_initial_fit',ledger)
    initial_pool,pool_cost=initial_ensemble.predict(x[p0],folder/'shared_initial_pool',ledger)
    diagnostic,diagnostic_cost=initial_ensemble.predict(x[holdout],folder/'initial_uncertainty_holdout',ledger)
    np.savez_compressed(folder/'initial_uncertainty_holdout'/'evaluation_only.npz',indices=holdout,truth=y[holdout],candidate_id=ids[holdout])
    rows=[]
    for arm in ARMS:
        arm_started=time.perf_counter();known=initial.copy();queried=np.empty(0,int);remaining=p0.copy();arm_folder=folder/arm
        arm_folder.mkdir();model=initial_ensemble if arm in ['E','L','K'] else None
        fit_costs=[];prediction_costs=[];query_rows=[];context=None;context_path=None
        if arm in ['E','L','K']:
            fit_costs.append(initial_cost);prediction_costs.append(pool_cost)
        if arm=='T':
            context_path=arm_folder/'context_initial';context,cost=runtime.context(x[known],y[known],known,seed,context_path,ledger);fit_costs.append(cost)
        for batch in range(1,6):
            ledger.check();batch_folder=arm_folder/f'batch{batch}';batch_folder.mkdir()
            write(OUT/'active_action.json',{'seed':seed,'arm':arm,'batch':batch,'time_unix':time.time()})
            known_before=known.copy();batch_start=time.perf_counter();pseudo_indices=[];pseudo_values=[]
            source_files=[]
            if arm=='R':
                rng=np.random.default_rng(seed32(seed,3,batch));chosen=rng.choice(remaining,20,replace=False)
            elif arm=='T':
                prediction,cost=runtime.predict(context,x[remaining],batch_folder/'selection_prediction',ledger)
                prediction_costs.append(cost);np.save(batch_folder/'selection_prediction'/'query_indices.npy',remaining)
                chosen=select(remaining,prediction,ids)
            else:
                if batch==1:members=initial_pool;source_files.append('shared_initial_pool')
                else:
                    members,cost=model.predict(x[remaining],batch_folder/'prediction0',ledger)
                    prediction_costs.append(cost);np.save(batch_folder/'prediction0'/'query_indices.npy',remaining);source_files.append('prediction0')
                if arm!='K':
                    scores=members.mean(0) if arm=='E' else np.quantile(members,.1,axis=0,method='linear')
                    chosen=select(remaining,scores,ids)
                else:
                    temporary_pool=remaining.copy()
                    for step in range(20):
                        scores=np.quantile(members,.1,axis=0,method='linear');best=order(scores,ids[temporary_pool])[0]
                        selected=int(temporary_pool[best]);pseudo_indices.append(selected);pseudo_values.append(float(members[:,best].mean()))
                        write(batch_folder/'belief.json',{'pseudo_indices':pseudo_indices,'pseudo_values':pseudo_values,
                          'real_known':known_before.tolist(),'state':'TEMPORARY_NOT_RETURNED','step':step+1})
                        temporary_pool=temporary_pool[temporary_pool!=selected]
                        if step<19:
                            ledger.add('KB_temporary_updates_attempted')
                            temp,cost=fit(x[known_before],y[known_before],known_before,x[pseudo_indices],np.array(pseudo_values),seed,batch_folder/f'KB_fit{step+1:02d}',ledger)
                            fit_costs.append(cost);ledger.add('KB_temporary_updates_completed')
                            members,pcost=temp.predict(x[temporary_pool],batch_folder/f'prediction{step+1}',ledger)
                            prediction_costs.append(pcost);np.save(batch_folder/f'prediction{step+1}'/'query_indices.npy',temporary_pool)
                            del temp
                    chosen=np.array(pseudo_indices,dtype=int)
            selection_seconds=time.perf_counter()-batch_start
            assert len(chosen)==20 and len(set(chosen))==20 and set(chosen)<=set(remaining) and not set(chosen)&set(holdout)
            distance=np.min(np.sum(codes[chosen,None,:]!=codes[known_before][None,:,:],axis=2),axis=1)
            queried=np.r_[queried,chosen];known=np.r_[known,chosen];remaining=remaining[~np.isin(remaining,chosen)]
            # The first read of this batch's true targets occurs after all twenty IDs have been committed.
            write(batch_folder/'query_and_reveal.json',{'arm':arm,'batch':batch,'known_before':known_before.tolist(),
              'chosen':chosen.tolist(),'candidate_ids':ids[chosen].tolist(),'returned_truth':y[chosen].tolist(),
              'pseudo_values_discarded':pseudo_values,'reveal_after_complete_batch':True,'pseudo_retained_for_training':False,
              'nearest_real_known_hamming':distance.tolist(),'known_after':known.tolist()})
            feedback_start=time.perf_counter()
            if arm=='T':
                del context;context_path=batch_folder/'returned_context'
                context,cost=runtime.context(x[known],y[known],known,seed,context_path,ledger);fit_costs.append(cost)
            elif arm in ['E','L','K']:
                model,cost=fit(x[known],y[known],known,emptyx,emptyy,seed,batch_folder/'returned_fit',ledger);fit_costs.append(cost)
            feedback_seconds=time.perf_counter()-feedback_start
            result=discovery(y,p0,initial,queried,ids)
            result.update(seed=seed,arm=arm,batch=batch,queried=len(queried),total_known=len(known),
              mean_nearest_hamming=float(distance.mean()),new_first_fragments_in_batch=len(set(fragment[chosen])-set(fragment[known_before])),
              cumulative_new_first_fragments=len(set(fragment[queried])-set(fragment[initial])),
              selection_including_KB_seconds=selection_seconds,feedback_seconds=feedback_seconds)
            write(batch_folder/'metrics.json',result);rows.append(result)
            write(batch_folder/'COMPLETE.json',{'status':'COMPLETE_BATCH','queries':20,'pseudo_cleared':True})
        assert len(known)==300 and len(set(queried))==100
        if arm!='T':
            context_path=arm_folder/'final_common_context';context,eval_context_cost=runtime.context(x[known],y[known],known,seed,context_path,ledger)
        else:eval_context_cost=None
        holdout_pred,eval_predict_cost=runtime.predict(context,x[holdout],arm_folder/'final_holdout',ledger)
        np.savez_compressed(arm_folder/'final_holdout'/'evaluation.npz',indices=holdout,truth=y[holdout],candidate_id=ids[holdout],known=known)
        final={'seed':seed,'arm':arm,**discovery(y,p0,initial,queried,ids),'holdout':metric(y[holdout],holdout_pred,ids[holdout]),
          'selection_fit_seconds':sum(c['wall_seconds'] for c in fit_costs),
          'selection_predict_seconds':sum(c['wall_seconds'] for c in prediction_costs),
          'common_evaluation_context_seconds':eval_context_cost['wall_seconds'] if eval_context_cost else None,
          'common_evaluation_predict_seconds':eval_predict_cost['wall_seconds'],
          'T_evaluation_context_reused_from_final_feedback':arm=='T',
          'shared_initial_dependency_seconds':initial_cost['wall_seconds']+pool_cost['wall_seconds'] if arm in ['E','L','K'] else None,
          'arm_physical_wall_seconds':time.perf_counter()-arm_started,'final_context_path':str(context_path.relative_to(ROOT))}
        write(arm_folder/'final.json',final);del context
        if arm in ['E','L','K']:del model
    write(folder/'COMPLETE.json',{'status':'COMPLETE_SEED','arms':5,'batches':25,'queries':500,
      'wall_seconds':time.perf_counter()-started,'CPU_seconds':time.process_time()-cpu,'ledger':ledger.counts})
    return rows,time.perf_counter()-started

def main():
    p=read(CFG/'frozen_plan.json');checks();frame=pd.read_csv(ROOT/p['data_path'])
    assert len(frame)==2004 and frame.Sequence.str.len().eq(149).all() and frame.Sequence.is_unique
    x,codes=p12(frame.Sequence,p['positions']);np.savez_compressed(OUT/'canonical_inputs.npz',X=x,codes=codes,candidate_id=frame.candidate_id.to_numpy(dtype=str))
    ledger=Ledger(p);runtime=Runtime(p);write(OUT/'runtime_startup.json',runtime.startup)
    rows=[];times=[]
    for seed in p['seeds']:
        seed_started=time.perf_counter()
        item,duration=run_seed(seed,frame,x,codes,runtime,ledger)
        from .audit import seed_audit
        seed_audit(seed,frame)
        rows.extend(item);times.append(time.perf_counter()-seed_started)
        pd.DataFrame(rows).to_csv(OUT/'batch_metrics_running.csv',index=False)
        write(OUT/'progress.json',{'completed_seeds':len(times),'last_seed':seed,'time_unix':time.time(),'GPU_wall_seconds':time.time()-ledger.started,'ledger':ledger.counts})
        if len(times)==2:
            projected=max(times)*30*1.25+runtime.startup['runtime_setup_wall_seconds']
            gate={'complete_seed_seconds':times,'slower_seconds':max(times),'projected_30_seed_seconds_with_25percent':projected,
              'hard_GPU_cap_seconds':86400,'passed':projected<=86400,'method':'30 * slower full five-arm seed +25%, plus model startup; no score-based changes'}
            write(OUT/'precheck_budget_gate.json',gate)
            if not gate['passed']:raise TimeoutError('two_seed_precheck_projected_budget_exceeds24h')
        ledger.save()
    write(OUT/'model_COMPLETE.json',{'status':'COMPLETE_MODEL_MATRIX','seeds':30,'ledger':ledger.counts,'GPU_wall_seconds':time.time()-ledger.started})

if __name__=='__main__':main()
