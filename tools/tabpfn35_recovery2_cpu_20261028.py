from pathlib import Path
import json,subprocess,os,time,resource,shutil
root=Path('/home/hzeng/project/FAD_REFRESH_20261021');tag='tabpfn35_native_recovery2_20261028';out=root/'reports'/tag;old=root/'reports/tabpfn35_native_recovery1_20261028'
for name in ['native_static_checks.json','environment_lock.json']:shutil.copy2(old/name,out/name)
folder=out/'cpu_environment_verification';assert not folder.exists();folder.mkdir()
py='/home/hzeng/envs/tabpfn35_native_20261028/bin/python'
code="from pathlib import Path;from scripts.reproduction.tabpfn35_record_validation_20261028 import verify_cpu as v;from scripts.reproduction.tabpfn35_native_recovery2_20261028 import adapters;v.OUT=Path('reports/tabpfn35_native_recovery2_20261028/cpu_environment_verification');v.adapters=adapters;v.main()"
start=time.time();before=resource.getrusage(resource.RUSAGE_CHILDREN)
with (folder/'stdout.log').open('x') as log:r=subprocess.run([py,'-B','-c',code],cwd=root,env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'),stdout=log,stderr=subprocess.STDOUT)
after=resource.getrusage(resource.RUSAGE_CHILDREN);receipt={'actual_python':py,'requested_recovery1_alias_exists':False,'scope':'unchanged verify_cpu module, output redirected to independent server folder, actual new adapter tracing method injected','wall_seconds':time.time()-start,'child_CPU_seconds':after.ru_utime+after.ru_stime-before.ru_utime-before.ru_stime,'return_code':r.returncode,'model_contexts':0,'model_predicts':0,'CUDA_initialization_forbidden':True};(folder/'execution_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print((folder/'stdout.log').read_text());print(json.dumps(receipt));assert r.returncode==0
v=json.loads((folder/'verification.json').read_text());assert v['status']=='PASS_NATIVE_PREPROCESSING_CPU_RECORD_VERIFICATION' and not v['CUDA_initialized'] and not v['forbidden_operations_attempted'];print(json.dumps({'status':v['status'],'environment':v['environment'],'cases':[{k:c[k] for k in ['flow','variants','training_prefix_query_invariance','actual_training_changes_rejected','contaminated_training_prefix_rejected']} for c in v['cases']]}))
