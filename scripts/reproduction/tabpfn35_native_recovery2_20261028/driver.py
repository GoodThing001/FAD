"""Bounded single-GPU execution with exact child CPU and cold process wall."""
import argparse,os,sys,time,subprocess,signal,traceback,resource
from pathlib import Path
import psutil
from .common import ROOT,CFG,OUT,read,write


def run_action(spec,plan,limits):
    action=spec['id'];folder=OUT/'actions'/action;logdir=OUT/'action_logs';logdir.mkdir(exist_ok=True)
    if folder.exists():raise RuntimeError('no automatic model retry '+action)
    argv=[plan['executables'][spec['flow']],'-B','-m','scripts.reproduction.tabpfn35_native_recovery2_20261028.worker','--action',action]
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(plan['physical_GPU_index']),PYTHONHASHSEED='0',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONUNBUFFERED='1',TABPFN_DISABLE_TELEMETRY='1')
    start=time.time();peak_rss=None;peak_gpu=None;samples=[];reason=None;usage=None
    with (logdir/(action+'.log')).open('x') as log:
        proc=subprocess.Popen(argv,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            while True:
                pid,status,rusage=os.wait4(proc.pid,os.WNOHANG)
                if pid:
                    proc.returncode=os.waitstatus_to_exitcode(status);usage=rusage;break
                elapsed=time.time()-start;ledger=read(OUT/'call_ledger.json')
                if ledger.get('GPU_seconds',0)+elapsed>=86400:raise TimeoutError('cumulative_GPU24h')
                if time.time()-limits['started_unix']>=129600:raise TimeoutError('whole_active36h_conservative_elapsed_cap')
                try:owned=[psutil.Process(proc.pid)]+psutil.Process(proc.pid).children(recursive=True);rss=sum(v.memory_info().rss for v in owned if v.is_running())/2**30
                except psutil.NoSuchProcess:continue
                peak_rss=rss if peak_rss is None else max(peak_rss,rss)
                if rss>24:raise MemoryError('host_process_tree_RSS24GiB')
                raw=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],text=True);owned_ids={v.pid for v in owned};gpu=0.
                for line in raw.strip().splitlines():
                    cols=line.split(',')
                    if len(cols)==2 and cols[0].strip().isdigit() and int(cols[0]) in owned_ids:gpu+=float(cols[1].strip())/1024
                peak_gpu=gpu if peak_gpu is None else max(peak_gpu,gpu)
                if gpu>28:raise MemoryError('whole_GPU_process28GiB')
                sample={'time_unix':time.time(),'RSS_GiB':rss,'GPU_process_GiB':gpu};samples.append(sample)
                write(OUT/'active_action.json',dict(spec,PID=proc.pid,elapsed_seconds=elapsed,peak_RSS_GiB=peak_rss,peak_GPU_process_GiB=peak_gpu));time.sleep(1)
        except BaseException as exc:
            reason=repr(exc);os.killpg(proc.pid,signal.SIGTERM);_,status,usage=os.wait4(proc.pid,0);proc.returncode=os.waitstatus_to_exitcode(status)
    elapsed=time.time()-start;ledger=read(OUT/'call_ledger.json');ledger['GPU_seconds']=ledger.get('GPU_seconds',0)+elapsed;write(OUT/'call_ledger.json',ledger)
    result={'action':action,'stage':spec['stage'],'flow':spec['flow'],'seed':spec['seed'],'phase':spec['phase'],'query_rows':spec['query_rows'],'hardware':plan['admitted_hardware']['name'],'hardware_UUID':plan['admitted_hardware']['uuid'],'physical_GPU_index':plan['physical_GPU_index'],'argv':argv,'PID':proc.pid,'started_unix':start,'finished_unix':time.time(),'full_cold_process_seconds':elapsed,'CPU_user_seconds':usage.ru_utime if usage else None,'CPU_system_seconds':usage.ru_stime if usage else None,'full_child_CPU_seconds':usage.ru_utime+usage.ru_stime if usage else None,'peak_child_RSS_GiB':usage.ru_maxrss/2**20 if usage else None,'peak_tree_RSS_GiB_sampled':peak_rss,'peak_GPU_process_GiB_sampled':peak_gpu,'resource_samples':samples,'return_code':proc.returncode,'resource_stop':reason,'scope':'fresh process start -> imports/data/weight/encode/fit/predict/records -> exit; no fitted state reuse','cold_filesystem_cache':'operating-system page cache not cleared on shared host; cold means fresh process and context'}
    folder.mkdir(parents=True,exist_ok=True);write(folder/'physical_process_cost.json',result)
    if proc.returncode!=0 or reason:raise RuntimeError(reason or 'model action failed '+action)
    assert (folder/'COMPLETE.json').exists()
    return result


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);ap.add_argument('--log-dir',required=True);args=ap.parse_args()
    p=read(CFG/'frozen_plan.json');limits=read(CFG/'limits.json');results=[];failure=None
    assert read(OUT/'native_static_checks.json')['status']=='PASS_NATIVE_SCHEMA_FACTORY_CONFIG_NO_WEIGHT_LOADING'
    assert not (OUT/'action_schedule.json').exists(),'preserve existing action schedule, no automatic restart'
    from .schedule import create
    create();schedule=read(OUT/'action_schedule.json');execution=read(OUT/'execution_order.json')
    from .budget_contract import expected_completion,validate_limits
    expected=expected_completion(schedule,read(CFG/'inherited_ledger.json'),['synthetic_T'],3);validate_limits(expected,{'contexts_attempted':limits['contexts_cap'],'predicts_attempted':limits['predicts_cap'],'logical_views_charged':limits['logical_views_cap']});write(OUT/'expected_completion.json',expected)
    try:
        for index,key in enumerate(execution):
            spec=schedule[key];result=run_action(spec,p,limits);results.append(result)
            write(OUT/'progress.json',{'completed_actions':len(results),'complete_main_outputs':sum(r['stage']=='main' for r in results),'last':spec,'counts':read(OUT/'call_ledger.json')})
            if index==1:
                from .audit import audit_action
                for k in ['synthetic_T','synthetic_P','synthetic_C']:audit_action(schedule[k],p)
                write(OUT/'synthetic_admission.json',{'status':'PASS_3_NATIVE_CONTEXTS_9_PREDICTS_72_VIEWS','model_calls':read(OUT/'call_ledger.json'),'true_GBSA_scores_used':False})
            if index==13:
                from .audit import audit_action
                for k in execution[2:14]:audit_action(schedule[k],p)
                worst={flow:max(r['full_cold_process_seconds'] for r in results if r['stage']=='main' and r['flow']==flow) for flow in p['flows']}
                counts={flow:sum(schedule[k]['flow']==flow for k in execution[index+1:]) for flow in p['flows']}
                remaining=sum(worst[flow]*counts[flow] for flow in p['flows'])*1.25;spent=read(OUT/'call_ledger.json')['GPU_seconds'];active=time.time()-limits['started_unix']
                gate={'status':'PASS' if spent+remaining<=86400 and active+remaining+3600<=129600 else 'FAIL_BUDGET','slower_complete_unit_seconds_by_flow':worst,'remaining_contexts_by_flow':counts,'remaining_projection_with25percent_seconds':remaining,'GPU_spent_seconds':spent,'GPU_projected_total_seconds':spent+remaining,'active_elapsed_seconds':active,'active_projected_including1h_delivery_seconds':active+remaining+3600,'scope':'all remaining main plus18repeat plus18cold; synthetic already charged'}
                write(OUT/'complete_budget_admission.json',gate)
                if gate['status']!='PASS':raise TimeoutError('full_matrix_budget_projection')
    except BaseException as exc:
        failure={'reason':repr(exc),'traceback':traceback.format_exc(),'complete_actions':len(results),'ledger':read(OUT/'call_ledger.json')};write(OUT/'execution_FAILED.json',failure)
    from .analysis import deliver
    decision=deliver(results,failure,args.output)
    if decision['status']=='NOT_COMPLETE':raise RuntimeError((failure or decision.get('audit_failure') or {}).get('reason','NOT_COMPLETE'))
if __name__=='__main__':main()
