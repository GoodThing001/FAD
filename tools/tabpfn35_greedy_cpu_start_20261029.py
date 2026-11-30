from pathlib import Path
import json,os,subprocess,time
root=Path('/home/hzeng/project/FAD_REFRESH_20261021');tag='tabpfn35_vs_tabicl_greedy_20261029';out=root/'reports'/tag/'execution_preparation';receipt=out/'cpu_launch.json';assert not receipt.exists()
env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONUNBUFFERED='1',PYTHONHASHSEED='0',CUDA_VISIBLE_DEVICES='')
argv=['/home/hzeng/envs/tabpfn35_native_20261028/bin/python','-B','-m','scripts.reproduction.'+tag+'.cpu_verify']
with (out/'cpu_verification.log').open('x') as f:p=subprocess.Popen(argv,cwd=root,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
v={'PID':p.pid,'started_unix':time.time(),'argv':argv,'scope':'CPU native preprocessing/controller only; no model or weight loading'};receipt.write_text(json.dumps(v,indent=2)+'\n');print(json.dumps(v))
