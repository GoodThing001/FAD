from pathlib import Path
import json,shutil,subprocess,time,psutil,numpy as np
root=Path('/home/hzeng/project/FAD_REFRESH_20261021');old=root/'reports/tabpfn35_native_20261028';tag='tabpfn35_native_recovery1_20261028';out=root/'reports'/tag
read=lambda p:json.loads(p.read_text())
assert read(out/'CPU_diagnosis/complete.json')['status']=='PASS_CPU_RECORD_DIAGNOSIS_NO_MODEL_CALLS'
assert read(old/'call_ledger.json')==read(out/'call_ledger.json')
assert read(root/'configs/experiments/tabpfn35_native_20261028/shared_outer_splits.json')==read(root/'configs/experiments'/tag/'shared_outer_splits.json')
z=np.load(out/'synthetic_inputs.npz');tf=old/'actions/synthetic_T';idx=np.load(tf/'input_indices_and_truth.npz');assert np.array_equal(idx['train'],z['train']) and np.array_equal(idx['test'],z['query']) and np.array_equal(idx['truth'],z['labels'][z['query']])
for variant in ['original','single','changed']:
 a=np.load(tf/variant/'prediction.npz');assert a['raw_views'].shape[0]==8 and np.allclose(a['raw_views'].mean(0),a['prediction'],atol=1e-5,rtol=1e-5);assert read(tf/variant/'forward_precision_actual.json')['training_snapshot_unchanged']
for name in ['native_static_checks.json','environment_lock.json']:shutil.copy2(old/name,out/name)
(out/'actions').mkdir(exist_ok=True);shutil.copytree(tf,out/'actions/synthetic_T');shutil.copytree(old/'actions/synthetic_P',out/'inherited_failed_action')
(out/'reuse_admission.json').write_text(json.dumps({'status':'PASS_EXACT_ACCEPTED_T_SYNTHETIC_ONLY','source_T':str(tf),'source_failed_P':str(old/'actions/synthetic_P'),'accepted_reused_contexts':1,'accepted_reused_predicts':3,'inherited_cumulative_attempts':read(old/'call_ledger.json'),'additional_model_calls':0,'P_failed_outputs_not_reused_as_accepted':True},indent=2)+'\n')
raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,name,memory.total,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True);line=next(v for v in raw.splitlines() if v.split(',')[0].strip()=='1');free=float(line.split(',')[3])/1024
v={'time_unix':time.time(),'GPU_csv':raw,'selected_free_GiB':free,'available_RAM_GiB':psutil.virtual_memory().available/2**30,'status':'PASS' if free>=16 and psutil.virtual_memory().available/2**30>=24 else 'RESOURCE_BLOCK','model_calls':0};(out/'prelaunch_resource_admission.json').write_text(json.dumps(v,indent=2)+'\n');print(json.dumps(v));assert v['status']=='PASS'
