"""Sequential authorized development with a bounded subprocess tree and no retries."""
from pathlib import Path
import json,os,signal,subprocess,sys,time,traceback
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from scripts.reproduction.ernie_round13_B_20261026.common import Budget,CFG,REPORT,ROOT,out,read,write,plan,RUN_PREFIX
PY='/home/hzeng/envs/FAD_env/bin/python'
ERNIE='/home/hzeng/envs/ernie_round13_feasibility_20261026/bin/python'

def execute(name,encoder=False,model=False):
    b=Budget();d=b.check();remaining=plan()['batch_deadline_unix']-time.time()
    if model:remaining=min(remaining,3600-d['model_wall_seconds'])
    if encoder:remaining=min(remaining,600-d['encoder_wall_seconds'])
    started=time.perf_counter();command=[ERNIE if encoder else PY,'scripts/run_experiment.py',str((CFG/(name+'.json')).relative_to(ROOT)),'--run-id',RUN_PREFIX+name]
    print('START',name,flush=True)
    process=subprocess.Popen(command,cwd=ROOT,start_new_session=True)
    try:code=process.wait(timeout=max(.01,remaining))
    except BaseException:
        os.killpg(process.pid,signal.SIGKILL);process.wait();raise
    elapsed=time.perf_counter()-started
    path=REPORT/'stages'/(RUN_PREFIX+name+'.json')
    # Entrypoints name their clock from the immutable runner directory.
    if not path.exists():path=REPORT/'stages'/(name+'.json')
    measured=read(path)['wall_seconds'] if path.exists() else 0
    overhead=max(0,elapsed-measured);d=read(b.path)
    if model:d['model_wall_seconds']+=overhead
    if encoder:d['encoder_wall_seconds']+=overhead
    write(b.path,d);write(REPORT/'process_costs'/(name+'.json'),{'wall_seconds':elapsed,'entrypoint_wall_seconds':measured,'runner_and_process_overhead_seconds':overhead,'encoder':encoder,'model':model})
    if code or not (ROOT/'runs'/(RUN_PREFIX+name)/'DONE').exists():raise RuntimeError('failed_stage_'+name)
    b.check();print('DONE',name,round(elapsed,3),flush=True)
    return elapsed

def timing():
    import pandas as pd
    df=pd.read_csv(ROOT/'data/latest_20261021/dataset.csv',usecols=['Sequence','candidate_id'])
    rows=[]
    for seed in plan()['timing_seeds']:
        indexes=read(REPORT/'splits'/f'{seed}.json')['test']
        for arm in ['T','B','M_B_RND','M_B_PRIOR']:
            for size in [1,401]:
                start=time.perf_counter();unit=f'timing_{seed}_{arm}_{size}';ix=indexes[:size]
                write(REPORT/'queries'/(unit+'.json'),{'canonical_index':ix,'candidate_id':df.candidate_id.iloc[ix].tolist(),'sequences':df.Sequence.iloc[ix].tolist(),'labels_in_payload':False})
                extract=0.0
                if arm in ['B','M_B_RND']:extract=execute(unit+'_encoder',True,True)
                infer=execute(unit+'_predict',False,True)
                rows.append({'seed':seed,'arm':arm,'n_query':size,'complete_e2e_seconds':time.perf_counter()-start,'encoder_subprocess_seconds':extract if arm in ['B','M_B_RND'] else None,'TabICL_subprocess_seconds':infer})
                write(REPORT/'endpoint_timings.json',{'status':'RUNNING' if len(rows)<24 else 'COMPLETE','rows':rows})

def main():
    REPORT.mkdir(parents=True,exist_ok=True)
    try:
        for name,encoder,model in [('prepare',False,False),('extract',True,True),('trees',False,False),('random',False,True),('motif',False,True)]:execute(name,encoder,model)
        timing()
        execute('feature_audit',True,True)
        execute('context_audit',False,True)
        execute('independent_audit',False,False)
        write(REPORT/'BATCH_COMPLETE.json',{'status':'COMPLETE_AUTHORIZED_B_SUBSET','completed_unix':time.time(),'elapsed_seconds':time.time()-plan()['batch_start_unix'],'ledger':Budget().check(),'formal_prediction_cells':480,'A_not_run':True,'confirmation_started':False})
    except BaseException:
        write(REPORT/'FAILED.json',{'status':'STOPPED_NO_RETRY','time_unix':time.time(),'reason':traceback.format_exc(),'ledger':read(REPORT/'call_ledger.json') if (REPORT/'call_ledger.json').exists() else None})
        raise
if __name__=='__main__':main()
