from pathlib import Path
import subprocess,os,json,time
root=Path('/home/hzeng/project/FAD_REFRESH_20261021');tag='tabpfn35_native_recovery1_20261028';out=root/'reports'/tag
assert not (root/'runs'/f'{tag}_execution').exists()
assert json.loads((out/'prelaunch_resource_admission.json').read_text())['status']=='PASS'
assert json.loads((out/'call_ledger.json').read_text())['contexts_attempted']==2
assert not (out/'action_schedule.json').exists()
py='/home/hzeng/envs/tabicl_round15_feasibility_20261026/bin/python'
log=(out/'nohup.log').open('x')
args=['nohup',py,'-B','scripts/run_experiment.py',f'configs/experiments/{tag}/execution.json','--run-id',f'{tag}_execution']
p=subprocess.Popen(args,cwd=root,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONUNBUFFERED='1'))
v={'PID':p.pid,'launched_unix':time.time(),'argv':args,'GPU_physical':1,'budget_start_unchanged':1793177214.6371996,'contexts_cap':220,'predicts_cap':226,'views_cap':1808}
(out/'launch_receipt.json').write_text(json.dumps(v,indent=2)+'\n');print(json.dumps(v))
