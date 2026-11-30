from pathlib import Path
import sys,subprocess,venv,json,time,zipfile,hashlib
root=Path('/home/hzeng/project/FAD_REFRESH_20261021');tag='tabpfn35_native_recovery1_20261028';out=root/'reports'/tag;assets=root/'external'/tag;env=Path('/home/hzeng/envs')/tag
start=time.time();cpu=time.process_time();assert not env.exists(),'preserve existing independent environment'
source=assets/'TabPFN-c70b6ef0488858d32244c52222abfc0c5be207d6'
if not source.exists():
 with zipfile.ZipFile(source.with_suffix('.zip')) as z:z.extractall(assets)
weight=assets/'tabpfn-v3.5-20260909.safetensors';assert weight.stat().st_size==876027932
with weight.open('rb') as f:
 digest=hashlib.sha256()
 for chunk in iter(lambda:f.read(4*2**20),b''):digest.update(chunk)
assert digest.hexdigest()=='ece4d67eadfea42eb0e610df5189bea60cb7f31073d81e9c7a019b76eacf0be3'
venv.EnvBuilder(system_site_packages=True,with_pip=True).create(env)
site=env/'lib/python3.10/site-packages';(site/'readonly_existing_numeric_dependencies.pth').write_text('/home/hzeng/envs/tabicl_round15_feasibility_20261026/lib/python3.10/site-packages\n')
python=env/'bin/python'
commands=[[str(python),'-m','pip','install','--no-index','--no-deps',str(next((assets/'wheels').glob('skrub-0.10.0-*.whl')))],[str(python),'-m','pip','install','--no-index','--no-deps','--no-build-isolation',str(source)]]
with (out/'environment_install.log').open('x') as log:
 for cmd in commands:subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
code="import tabpfn,importlib.metadata as m,json;from packaging.requirements import Requirement;names=sorted(set(d.metadata['Name'] for d in m.distributions() if d.metadata['Name']));v={'tabpfn_file':tabpfn.__file__,'packages':{k:m.version(k) for k in names},'model_calls':0};assert m.version('tabpfn')=='9.0.0';assert 'tabpfn35_native_recovery1_20261028' in tabpfn.__file__;print(json.dumps(v))"
result=subprocess.check_output([str(python),'-B','-c',code],text=True);lock=json.loads(result);lock.update(environment=str(env),readonly_parent_numeric_site='/home/hzeng/envs/tabicl_round15_feasibility_20261026/lib/python3.10/site-packages',wall_seconds=time.time()-start,CPU_seconds=time.process_time()-cpu,model_calls=0,shared_environment_modified=False,weight_identity='PASS_OFFICIAL_BASE')
(out/'environment_lock.json').write_text(json.dumps(lock,indent=2)+'\n');print(json.dumps({'environment':str(env),'version':lock['packages']['tabpfn'],'source':lock['tabpfn_file'],'wall_seconds':lock['wall_seconds'],'model_calls':0}))
