"""Bounded two-arm controller, whole-episode admission, and final delivery."""
import argparse,os,time,subprocess,traceback,resource
import numpy as np,pandas as pd
from .common import ROOT,CFG,OUT,TAG,read,write,representations,metrics
from .replay import request
from .protocol import Oracle
from .execution import run_action
def run_arm(stage,seed,arm,plan):
    logs=OUT/'controller_logs';logs.mkdir(exist_ok=True);path=OUT/'episodes'/stage/str(seed)/arm
    argv=[plan['executables']['T'],'-B','-m','scripts.reproduction.'+TAG+'.replay','--stage',stage,'--seed',str(seed),'--arm',arm]
    env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONUNBUFFERED='1',PYTHONHASHSEED='0');start=time.time()
    with (logs/f'{stage}_{seed}_{arm}.log').open('x') as log:
        process=subprocess.Popen(argv,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT);_,status,usage=os.wait4(process.pid,0);process.returncode=os.waitstatus_to_exitcode(status)
    value={'stage':stage,'seed':seed,'arm':arm,'started_unix':start,'finished_unix':time.time(),'full_cold_replay_wall_seconds':time.time()-start,'full_controller_and_waited_descendant_CPU_seconds':usage.ru_utime+usage.ru_stime,'return_code':process.returncode,'scope':'new controller process startup,imports,encoding,6 fresh model contexts,5 batch submissions/returns,6 own holdout predictions,records and exit; excludes cross evaluation; OS page cache not cleared','aggregation':'parent of six physical model-worker actions; do not sum parent and child','hardware':plan['admitted_hardware']};write(path/'cold_replay_cost.json',value)
    if process.returncode:raise RuntimeError('arm_controller_failed:'+f'{stage}_{seed}_{arm}')
    assert (path/'COMPLETE.json').exists();return value
def synthetic(plan,schedule):
    z=np.load(OUT/'synthetic_inputs.npz');ids=z['ids'];codes=z['codes'];initial=z['initial'];pool=z['pool'];holdout=z['holdout'];chosen=z['fixed_returned'];truth=z['y'];summary=[]
    for arm in ['T','C']:
        x=z['P12'] if arm=='T' else z['C12'];oracle=Oracle(truth,initial,pool,holdout,ids);known=initial.copy();labels=oracle.initial_labels();changed=codes[pool].copy();changed[:,0]=(changed[:,0]+1)%4;changed_x=np.eye(4,dtype=np.float32)[changed].reshape(len(pool),48) if arm=='T' else np.array(list('ACGU'))[changed]
        spec=next(v for v in schedule if v['id']==f'synthetic_{arm}_200');queries={'pool':(pool,x[pool],codes[pool],ids[pool]),'holdout':(holdout,x[holdout],codes[holdout],ids[holdout]),'single':(pool[:1],x[pool[:1]],codes[pool[:1]],ids[pool[:1]]),'changed_pool':(pool,changed_x,changed,ids[pool])};folder=request(spec,known,labels,codes,x,ids,queries);run_action(spec)
        commit=OUT/'synthetic_fixture'/arm;oracle.submit(chosen,commit);returned=oracle.reveal(chosen);known=np.r_[known,chosen];labels=np.r_[labels,returned];remaining=pool[~np.isin(pool,chosen)];spec2=next(v for v in schedule if v['id']==f'synthetic_{arm}_220');request(spec2,known,labels,codes,x,ids,{'pool':(remaining,x[remaining],codes[remaining],ids[remaining])});run_action(spec2)
        a=np.load(folder/'pool/prediction.npz')['prediction'][0];b=np.load(folder/'single/prediction.npz')['prediction'][0];record={'arm':arm,'single_vs_batch_absolute_difference':float(abs(a-b)),'single_vs_batch_relative_difference':float(abs(a-b)/max(abs(a),1e-12)),'new_known_rows':220,'remaining_pool_rows':1383,'not_a_scientific_acquisition_result':True}
        if arm=='C':
            old=read(folder/'fitted_contract_actual.json');new=read(OUT/'actions'/spec2['id']/'fitted_contract_actual.json');assert set(old['ordinal_categories'][0])=={'A','C','G'} and set(new['ordinal_categories'][0])=={'A','C','G','U'};record['dictionary_rebuilt_with_new_U']=True
        summary.append(record)
    from .audit import audit_action
    for spec in schedule:
        if spec['stage']=='synthetic':audit_action(spec,plan)
    write(OUT/'synthetic_admission.json',{'status':'PASS_DYNAMIC_MODELS_4_CONTEXTS_10_PREDICTS_80_VIEWS','cases':summary,'additional_model_calls':0})
def episode(stage,seed,plan,schedule,data):
    start=time.time();root=OUT/'episodes'/stage/str(seed);arms=['T','C'] if plan['seeds'].index(seed)%2==0 else ['C','T'];costs=[run_arm(stage,seed,arm,plan) for arm in arms];codes,p12,c12=representations(data.Sequence,plan['positions_1based']);ids=data.candidate_id.to_numpy(dtype=str);truth=data.gbsa.to_numpy(float);split=next(v for v in read(CFG/'shared_splits.json') if v['seed']==seed);holdout=np.array(split['holdout']);cells=[]
    for arm in ['T','C']:
        receipt=read(root/arm/'COMPLETE.json');row=read(OUT/'actions'/receipt['final_own_holdout_action']/'holdout_metrics.json');cells.append(dict(row,selected_by=arm,evaluator=arm,source='reused final native diagonal; no new context or predict'))
    for evaluator in arms:
        selected='C' if evaluator=='T' else 'T';known=np.load(root/selected/'final_labels.npz');x=p12 if evaluator=='T' else c12;spec=next(v for v in schedule if v['id']==f'{stage}_{seed}_{evaluator}_on_{selected}');folder=request(spec,known['indices'],known['labels'],codes,x,ids,{'holdout':(holdout,x[holdout],codes[holdout],ids[holdout])});run_action(spec);prediction=np.load(folder/'holdout/prediction.npz')['prediction'];row={'stage':stage,'seed':seed,'selected_by':selected,'evaluator':evaluator,'action':spec['id'],'source':'independent final cross context','known_rows':300,**metrics(truth[holdout],prediction,ids[holdout])};write(folder/'holdout_metrics.json',row);cells.append(row)
    pd.DataFrame(cells).to_csv(root/'final_cross_evaluation_2x2.csv',index=False);write(root/'COMPLETE.json',{'status':'COMPLETE_PAIRED_EPISODE','seed':seed,'stage':stage,'contexts':14,'predicts':24,'started_unix':start,'finished_unix':time.time(),'full_episode_wall_seconds':time.time()-start,'arm_order':arms});return time.time()-start
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True);parser.add_argument('--log-dir',required=True);args=parser.parse_args();start=time.time();cpu=time.process_time();plan=read(CFG/'frozen_plan.json');limits=read(CFG/'limits.json');schedule=read(CFG/'schedule.json');failure=None
    assert read(OUT/'execution_preparation/cpu_environment_verification/execution_receipt.json')['status']=='PASS_ORIGINAL_LINUX_ENVIRONMENT_AND_CONTROLLER'
    assert not (OUT/'call_ledger.json').exists(),'no automatic restart'
    from .budget_contract import derive
    expected=derive(schedule,read(OUT/'command_validation/budget_contract.json'));assert expected==read(CFG/'expected_completion.json')
    write(OUT/'call_ledger.json',{**{k:0 for k in ['contexts_attempted','contexts_returned','contexts_completed','predicts_attempted','predicts_returned','predicts_completed','logical_views_charged','logical_views_returned','logical_views_completed']},'GPU_seconds':0.0})
    try:
        synthetic(plan,schedule);data=pd.read_csv(ROOT/plan['data_path']);elapsed=[]
        for i,seed in enumerate(plan['seeds']):
            if time.time()>=limits['original_deadline_unix']:raise TimeoutError('whole_task36h')
            elapsed.append(episode('main',seed,plan,schedule,data));write(OUT/'progress.json',{'complete_main_seeds':i+1,'complete_main_arms':2*(i+1),'current_seed':seed,'calls':read(OUT/'call_ledger.json')})
            if i==1:
                from .audit import audit_episode
                for s in plan['seeds'][:2]:audit_episode('main',s,plan,data)
                remaining=(28+3)*max(elapsed)*1.25;spent=read(OUT/'call_ledger.json')['GPU_seconds'];passed=spent+remaining<=86400 and time.time()+remaining+3600<=limits['original_deadline_unix'];write(OUT/'complete_budget_admission.json',{'status':'PASS' if passed else 'FAIL_BUDGET','first2_full_episode_wall_seconds':elapsed,'remaining_main_episodes':28,'remaining_repeat_episodes':3,'margin':.25,'remaining_projection_seconds':remaining,'GPU_spent_seconds':spent,'projected_model_stage_seconds_conservative':spent+remaining,'delivery_and_array_audit_reserve_seconds':3600,'whole_original_deadline_unix':limits['original_deadline_unix'],'technical_replacements_used':0,'scope':'all6 states,5 submissions/returns,all nativeholdout,2 cross contexts for each main and repeat seed; no extra cold calls'})
                if not passed:raise TimeoutError('complete_matrix_budget_admission')
        for i,seed in enumerate(plan['repeat_seeds']):episode('repeat',seed,plan,schedule,data);write(OUT/'repeat_progress.json',{'complete_repeat_seeds':i+1,'last_seed':seed})
    except BaseException as exc:failure={'reason':repr(exc),'traceback':traceback.format_exc()};write(OUT/'execution_FAILED.json',failure)
    from .analysis import deliver
    decision=deliver(plan,schedule,failure,args.output)
    write(OUT/'driver_process_cost.json',{'started_unix':start,'finished_unix':time.time(),'driver_wall_including_all_children_and_delivery_seconds':time.time()-start,'driver_self_CPU_body_seconds':time.process_time()-cpu,'driver_self_CPU_since_process_start_seconds':sum(resource.getrusage(resource.RUSAGE_SELF)[:2]),'aggregation':'parent of arm controllers and model workers; not additive to child wall','additional_model_calls':0})
    if decision['status']=='NOT_COMPLETE':raise RuntimeError('NOT_COMPLETE')
if __name__=='__main__':main()
