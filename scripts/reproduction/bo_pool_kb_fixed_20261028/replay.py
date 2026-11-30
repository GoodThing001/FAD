"""Revised K trajectory with fixed real-data epochs and reused unchanged arms."""
import time,traceback,signal
import numpy as np
import pandas as pd
from .common import ROOT,CFG,OUT,OLD,read,write,split,p12,order,metric,Ledger,diagnostics
from .deep import fit_real,fit_fixed
from .tabicl import Runtime
from scripts.reproduction.bo_pool_refresh_20261028.replay import discovery

def select_batch(x,known_y,known_before,remaining,ids,model,base,path,batch,seed,epoch_source,epochs,costs,prediction_costs,ledger):
    """Choose one complete batch from known labels and candidate features only."""
    if batch==1:members=np.load(base/'shared_initial_pool/predictions.npz')['members']
    else:
        members,cost=model.predict(x[remaining],path/'prediction0',ledger);prediction_costs.append(cost)
        np.save(path/'prediction0/query_indices.npy',remaining)
    temporary=remaining.copy();pseudo_indices=[];pseudo_values=[]
    for step in range(20):
        ledger.check();scores=np.quantile(members,.1,axis=0,method='linear');i=order(scores,ids[temporary])[0]
        selected=int(temporary[i]);pseudo_indices.append(selected);pseudo_values.append(float(members[:,i].mean()))
        write(path/'belief.json',{'real_known':known_before.tolist(),'pseudo_indices':pseudo_indices,'pseudo_values':pseudo_values,
          'step':step+1,'state':'TEMPORARY_NOT_RETURNED','fixed_epochs':epochs,'epoch_source':str(epoch_source.relative_to(ROOT))})
        temporary=temporary[temporary!=selected]
        if step<19:
            ledger.action_start(seed=seed,arm='K',batch=batch,step=step+1,epochs=epochs,epoch_source=str(epoch_source.relative_to(ROOT)),kind='fixed_epoch_KB')
            ledger.add('KB_temporary_updates_attempted')
            temp,cost=fit_fixed(x[known_before],known_y,known_before,x[pseudo_indices],np.array(pseudo_values),seed,
              epoch_source,path/f'KB_fit{step+1:02d}',ledger)
            costs.append(cost);ledger.add('KB_temporary_updates_completed')
            members,pcost=temp.predict(x[temporary],path/f'prediction{step+1}',ledger);prediction_costs.append(pcost)
            np.save(path/f'prediction{step+1}/query_indices.npy',temporary);del temp
    return np.array(pseudo_indices,int),pseudo_values


def run_seed(seed,frame,x,codes,runtime,ledger):
    began=time.perf_counter();cpu=time.process_time();base=OUT/'seeds'/str(seed);folder=base/'K';folder.mkdir(exist_ok=False)
    initial,pool0,holdout=split(len(frame),seed);known=initial.copy();remaining=pool0.copy();queried=np.empty(0,int)
    ids=frame.candidate_id.to_numpy(dtype=str);y=frame.gbsa.to_numpy(float)
    epoch_source=base/'shared_initial_fit';model=None;costs=[read(epoch_source/'cost.json')]
    prediction_costs=[read(base/'shared_initial_pool/cost.json')];batch_rows=[]
    for batch in range(1,6):
        path=folder/f'batch{batch}';path.mkdir();known_before=known.copy();batch_start=time.perf_counter();fit_before=len(costs);pred_before=len(prediction_costs)
        epochs=[read(epoch_source/f'member{i}.json')['selected_epoch'] for i in range(5)]
        scale=read(epoch_source/'training_contract.json')['final_scale_real_known_only']
        write(path/'batch_training_rule.json',{'known_before':known_before.tolist(),'epoch_source':str(epoch_source.relative_to(ROOT)),
          'epochs':epochs,'scale_from_real_D':scale,'frozen_before_placeholders_unix':time.time(),
          'temporary_validation_allowed':False,'temporary_refit_starts_from_member_initialization':True})
        ledger.action_start(seed=seed,arm='K',batch=batch,step=0,epoch_source=str(epoch_source.relative_to(ROOT)),epochs=epochs,kind='real_state_prediction')
        chosen,pseudo_values=select_batch(x,y[known_before].copy(),known_before,remaining,ids,model,base,path,batch,seed,epoch_source,epochs,costs,prediction_costs,ledger)
        assert len(chosen)==len(set(chosen))==20 and set(chosen)<=set(remaining) and not set(chosen)&set(holdout)
        write(path/'batch_selection.json',{'chosen':chosen.tolist(),'candidate_ids':ids[chosen].tolist(),
          'committed_unix':time.time(),'all20_selected_before_truth_read':True,'pseudo_values':pseudo_values})
        selection_seconds=time.perf_counter()-batch_start
        new_queried=np.r_[queried,chosen];diag=diagnostics(codes,chosen,known_before,initial,new_queried)
        # The fixed-epoch selector has finished. This boundary reveals the complete batch only.
        returned=y[chosen].copy();known=np.r_[known,chosen];remaining=remaining[~np.isin(remaining,chosen)];queried=new_queried
        write(path/'query_and_reveal.json',{'arm':'K','batch':batch,'known_before':known_before.tolist(),'chosen':chosen.tolist(),
          'candidate_ids':ids[chosen].tolist(),'returned_truth':returned.tolist(),'known_after':known.tolist(),
          'reveal_after_complete_batch':True,'revealed_unix':time.time(),'pseudo_values_discarded':pseudo_values,
          'pseudo_retained_for_training':False,**diag})
        feedback_start=time.perf_counter();epoch_source=path/'returned_fit'
        ledger.action_start(seed=seed,arm='K',batch=batch,kind='real_feedback_fit',true_rows=len(known))
        model,cost=fit_real(x[known],y[known],known,seed,epoch_source,ledger);costs.append(cost)
        feedback_seconds=time.perf_counter()-feedback_start
        row={'seed':seed,'arm':'K','batch':batch,'queried':len(queried),'total_known':len(known),**discovery(y,pool0,initial,queried,ids),
          **{k:v for k,v in diag.items() if k!='nearest_real_known_hamming'},'selection_including_KB_seconds':selection_seconds,
          'feedback_seconds':feedback_seconds,'new_primary_fit_seconds':sum(v['wall_seconds'] for v in costs[fit_before:]),
          'new_primary_predict_seconds':sum(v['wall_seconds'] for v in prediction_costs[pred_before:]),
          'temporary_states':19,'temporary_member_phases':95,'real_member_phases':10,'temporary_validation_forwards':0}
        write(path/'metrics.json',row);batch_rows.append(row)
        write(path/'COMPLETE.json',{'status':'COMPLETE_FIXED_EPOCH_KB_BATCH','queries':20,'pseudo_cleared':True})
    ledger.action_start(seed=seed,arm='K',kind='common_TabICL_final_evaluation',true_rows=len(known))
    context,context_cost=runtime.context(x[known],y[known],known,seed,folder/'final_common_context',ledger)
    pred,prediction_cost=runtime.predict(context,x[holdout],folder/'final_holdout',ledger)
    np.savez_compressed(folder/'final_holdout/evaluation.npz',indices=holdout,truth=y[holdout],candidate_id=ids[holdout],known=known)
    final={'seed':seed,'arm':'K',**discovery(y,pool0,initial,queried,ids),'holdout':metric(y[holdout],pred,ids[holdout]),
      'selection_fit_seconds':sum(v['wall_seconds'] for v in costs),'selection_predict_seconds':sum(v['wall_seconds'] for v in prediction_costs),
      'common_evaluation_context_seconds':context_cost['wall_seconds'],'common_evaluation_predict_seconds':prediction_cost['wall_seconds'],
      'shared_initial_dependency_seconds':read(base/'shared_initial_fit/cost.json')['wall_seconds']+read(base/'shared_initial_pool/cost.json')['wall_seconds'],
      'arm_physical_wall_seconds':time.perf_counter()-began,'new_CPU_seconds':time.process_time()-cpu,
      'final_context_path':str((folder/'final_common_context').relative_to(ROOT)),'T_evaluation_context_reused_from_final_feedback':False,
      'execution_phase':p_tag(),'selection_version':'KB_FIXED_REAL_EPOCHS','new_real_fit_states':5,'new_temporary_states':95}
    final['resident_standalone_flow_seconds']=final['arm_physical_wall_seconds']+final['shared_initial_dependency_seconds']
    write(folder/'final.json',final)
    write(folder/'COMPLETE.json',{'status':'COMPLETE_K_ARM','queries':100,'new_model_states':100})
    del model,context
    return time.perf_counter()-began

def p_tag():return read(CFG/'frozen_plan.json')['tag']

def main():
    p=read(CFG/'frozen_plan.json');assert read(OUT/'reuse_admission.json')['status']=='PASS_UNCHANGED_REUSE_AND_FIXED_EPOCH_INTERFACE'
    ledger=Ledger(p)
    def interrupted(signum,frame):raise RuntimeError('owned_model_process_termination_signal')
    signal.signal(signal.SIGTERM,interrupted)
    try:
        frame=pd.read_csv(ROOT/p['data_path']);z=np.load(OUT/'canonical_inputs.npz');x=z['X'];codes=z['codes']
        runtime=Runtime(p);write(OUT/'runtime_startup.json',runtime.startup);new_times=[];valid_times=[]
        for seed in p['seeds']:
            start=time.perf_counter();run_seed(seed,frame,x,codes,runtime,ledger)
            from .audit import seed_audit
            seed_audit(seed,frame)
            new_elapsed=time.perf_counter()-start;new_times.append(new_elapsed)
            old_seed=read(OLD/'seeds'/str(seed)/'COMPLETE.json')['wall_seconds']
            old_K=read(OLD/'seeds'/str(seed)/'K/final.json')['arm_physical_wall_seconds']
            old_retained=old_seed-old_K;assert old_retained>0
            valid_times.append(old_retained+new_elapsed)
            write(OUT/'seeds'/str(seed)/'COMPLETE.json',{'status':'COMPLETE_REVISED_FIVE_ARM_SEED','arms':5,'batches':25,
              'new_K_and_audit_wall_seconds':new_elapsed,'retained_old_nonK_observed_seconds':old_retained,
              'assembled_full_five_arm_seconds':old_retained+new_elapsed,'precheck_scope':'measured disjoint retained old interval + actual new K and audit; resident, not separately measured cold process'})
            write(OUT/'progress.json',{'completed_seeds':len(new_times),'seed':seed,'time_unix':time.time(),'new_counts':ledger.new_counts,'cumulative_counts':ledger.counts})
            if len(new_times)==2:
                startup=runtime.startup['runtime_setup_wall_seconds']
                full_projection=30*max(valid_times)*1.25+startup
                cumulative_projection=p['inherited_GPU_seconds']+time.time()-ledger.started+28*max(new_times)*1.25
                gate={'valid_full_seed_measured_components_seconds':valid_times,'new_K_complete_seed_seconds':new_times,
                  'full_valid_30_seed_projection_seconds':full_projection,'cumulative_research_projection_seconds':cumulative_projection,
                  'inherited_GPU_seconds':p['inherited_GPU_seconds'],'cap_seconds':86400,
                  'passed':bool(full_projection<=86400 and cumulative_projection<=86400),
                  'old_reused_costs_not_zero':True,'standalone_cold_process_seconds':None}
                write(OUT/'precheck_budget_gate.json',gate)
                if not gate['passed']:raise TimeoutError('two_seed_valid_matrix_or_cumulative_budget_projection_failed')
            ledger.save()
        write(OUT/'model_COMPLETE.json',{'status':'COMPLETE_FIXED_KB_MODEL_ACTIONS','new_counts':ledger.new_counts,
          'cumulative_counts':ledger.counts,'new_GPU_wall_seconds':time.time()-ledger.started})
    except BaseException as exc:
        ledger.save();write(OUT/'model_FAILED.json',{'status':'NOT_COMPLETE','reason':repr(exc),'traceback':traceback.format_exc(),
          'active_action':ledger.action,'cumulative_counts':ledger.counts,'new_counts':ledger.new_counts});raise
    finally:
        import torch,resource
        write(OUT/'model_lifetime_resources.json',{'Torch_peak_allocated_GiB':torch.cuda.max_memory_allocated()/2**30,'Torch_peak_reserved_GiB':torch.cuda.max_memory_reserved()/2**30,'CPU_user_seconds':resource.getrusage(resource.RUSAGE_SELF).ru_utime,'CPU_system_seconds':resource.getrusage(resource.RUSAGE_SELF).ru_stime,'max_RSS_GiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20})

if __name__=='__main__':main()
