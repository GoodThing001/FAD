from pathlib import Path
import json,time,os,subprocess
root=Path('/home/hzeng/project/FAD_REFRESH_20261021');tag='tabpfn35_vs_tabicl_greedy_20261029';out=root/'reports'/tag
assert (out/'execution_preparation/admission.json').exists() and not (out/'launch_receipt.json').exists() and not list((root/'runs').glob(tag+'*'))
env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONUNBUFFERED='1',PYTHONHASHSEED='0',TABPFN_DISABLE_TELEMETRY='1',HF_HUB_OFFLINE='1')
argv=['nohup','/home/hzeng/envs/tabicl_round15_feasibility_20261026/bin/python','-B','scripts/reproduction/'+tag+'/run_lifecycle.py']
with (out/'nohup.log').open('x') as f:p=subprocess.Popen(argv,cwd=root,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
v={'PID':p.pid,'started_unix':time.time(),'argv':argv,'no_periodic_monitor_created':True};(out/'launch_receipt.json').write_text(json.dumps(v,indent=2)+'\n');print(json.dumps(v))
