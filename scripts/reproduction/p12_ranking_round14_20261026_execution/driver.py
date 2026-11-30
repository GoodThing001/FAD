"""Serial formal development, fixed repeats, timing and terminal independent audit."""
from pathlib import Path
import argparse,json,sys,time,traceback
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from scripts.reproduction.p12_ranking_round14_20261026_execution.common import REPORT,TAG,CAPS,Budget,plan,read,write
from scripts.reproduction.p12_ranking_round14_20261026_execution.process_accounting import NVML,execute


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--log-dir',required=True);a=p.parse_args()
    assert read(REPORT/'accounting_admission.json')['status']=='PASS_NO_MODEL_ACCOUNTING_ADMISSION'
    assert not (REPORT/'call_ledger.json').exists()
    write(REPORT/'call_ledger.json',{'status':'RUNNING','attempts':{k:0 for k in CAPS},'completed':{k:0 for k in CAPS},'GPU_stage_wall_seconds':0.,'actions_complete':0})
    (REPORT/'action_logs').mkdir();nvml=NVML()
    def action(name,mode,gpu=False,seed=None,role=None,arm=None,size=None):
        budget=Budget();d=budget.check();remaining=plan()['batch_deadline_unix']-time.time()
        if gpu:remaining=min(remaining,57600-d['GPU_stage_wall_seconds'])
        argv=[sys.executable,'-m','scripts.reproduction.'+TAG+'.worker','--mode',mode]
        for key,value in [('seed',seed),('role',role),('arm',arm),('size',size)]:
            if value is not None:argv.extend(['--'+key,str(value)])
        write(REPORT/'active_action.json',{'name':name,'mode':mode,'seed':seed,'role':role,'gpu':gpu,'started_unix':time.time()})
        print('START',name,flush=True)
        cost=execute(argv,REPORT/'action_logs'/(name+'.log'),ROOT,remaining,gpu,nvml)
        write(REPORT/'resources'/(name+'_process.json'),cost)
        d=read(budget.path)
        if gpu:d['GPU_stage_wall_seconds']+=cost['wall_seconds']
        d['actions_complete']+=1;write(budget.path,d)
        if cost['returncode'] or cost['failure']:raise RuntimeError('failed_action_'+name+': '+str(cost['failure']))
        if gpu and (cost['full_GPU_process_peak_GiB'] is None or cost['GPU_memory_samples']==0):raise RuntimeError('missing_GPU_process_memory_'+name)
        budget.check();print('DONE',name,round(cost['wall_seconds'],3),flush=True)
    try:
        action('prepare','prepare')
        for phase,seeds in [('random',range(151001,151031)),('group',range(153001,153031))]:
            for seed in seeds:
                action(f'main_{seed}_gpu','gpu',True,seed,'main')
                action(f'{seed}_trees','trees',False,seed)
                write(REPORT/'development_progress.json',{'status':'RUNNING','last_completed_seed':seed,'phase':phase,'time_unix':time.time()})
        for seed in plan()['budgets']['development_independent_repeat_seeds']:
            action(f'audit_{seed}_gpu','gpu',True,seed,'audit')
        action('all_tree_state_replays','tree_replay')
        import pandas as pd
        df=pd.read_csv(ROOT/'data/latest_20261021/dataset.csv',usecols=['Sequence','candidate_id'])
        for seed in plan()['budgets']['development_timing_seeds']:
            test=read(REPORT/'splits'/f'{seed}.json')['test']
            for size in [1,401]:
                ix=test[:size]
                write(REPORT/'queries'/f'{seed}_{size}.json',{'canonical_index':ix,'candidate_id':df.candidate_id.iloc[ix].tolist(),'sequences':df.Sequence.iloc[ix].tolist(),'query_labels_in_payload':False})
                for arm in ['M','R','T']:
                    action(f'timing_{seed}_{arm}_{size}','deploy',True,seed,arm=arm,size=size)
            action(f'tree_timing_{seed}','tree_timing',False,seed)
        action('independent_audit_analysis_report','audit')
        ledger=Budget().check();assert ledger['attempts']==ledger['completed']==CAPS
        result=read(REPORT/'stage_decision.json');assert result['independent_audit_complete']
        physical=[read(f) for f in (REPORT/'resources').glob('*_process.json')]
        costs=read(REPORT/'complete_cost_summary.json')
        import resource
        own=resource.getrusage(resource.RUSAGE_SELF)
        costs.update(full_child_CPU_seconds=sum(r['full_child_CPU_seconds'] for r in physical),
            driver_CPU_including_startup_seconds=own.ru_utime+own.ru_stime,
            sum_process_wall_seconds=sum(r['wall_seconds'] for r in physical),
            includes_terminal_independent_audit_process=True)
        write(REPORT/'complete_cost_summary.json',costs)
        result['budget']=ledger;result['batch_elapsed_seconds']=time.time()-plan()['batch_start_unix'];write(REPORT/'stage_decision.json',result)
        cells=pd.DataFrame([read(p) for p in sorted((REPORT/'cells').glob('*.json'))]);assert len(cells)==420
        cells.to_csv(ROOT/a.output,index=False,float_format='%.17g')
        ledger['status']='COMPLETE_DEVELOPMENT_NO_AUTOMATIC_CONFIRMATION';write(REPORT/'call_ledger.json',ledger)
        write(REPORT/'BATCH_COMPLETE.json',{'status':ledger['status'],'completed_unix':time.time(),'elapsed_seconds':time.time()-plan()['batch_start_unix'],'ledger':ledger,'formal_prediction_outputs':420,'confirmation_started':False})
    except BaseException as exc:
        write(REPORT/'FAILED.json',{'status':'STOPPED_NO_RETRY','type':type(exc).__name__,'reason':str(exc),'traceback':traceback.format_exc(),'time_unix':time.time(),'ledger':read(REPORT/'call_ledger.json')})
        raise


if __name__=='__main__':main()
