from pathlib import Path
import subprocess,json,time,os
ROOT=Path('/home/hzeng/project/FAD_REFRESH_20261021');TAG='tabpfn35_vs_tabicl_greedy_20261029';OUT=ROOT/'reports'/TAG
assert (ROOT/'runs'/f'{TAG}_execution'/'DONE').exists()
assert json.loads((OUT/'runner_lifecycle.json').read_text())['return_code']==0
assert not (OUT/'archive_launch.json').exists()
env=os.environ.copy();env.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
with (OUT/'archive_stdout.log').open('xb') as log:
    p=subprocess.Popen(['nohup','/home/hzeng/envs/tabicl_round15_feasibility_20261026/bin/python','-B',str(ROOT/'tools/tabpfn35_greedy_package_20261029.py')],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,env=env)
value={'PID':p.pid,'started_unix':time.time(),'model_calls_added':0};(OUT/'archive_launch.json').write_text(json.dumps(value,indent=2)+'\n');print(json.dumps(value))
