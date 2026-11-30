from pathlib import Path
import json,shutil,subprocess,time,psutil,numpy as np
import sys
root=Path('/home/hzeng/project/FAD_REFRESH_20261021');sys.path.insert(0,str(root));tag='tabpfn35_native_recovery2_20261028';out=root/'reports'/tag;old=root/'reports/tabpfn35_native_recovery1_20261028';read=lambda p:json.loads(p.read_text())
assert time.time()<1793306814.6371996
assert read(out/'cpu_environment_verification/verification.json')['status']=='PASS_NATIVE_PREPROCESSING_CPU_RECORD_VERIFICATION'
assert read(out/'call_ledger.json')==read(old/'call_ledger.json')
assert read(root/'configs/experiments'/tag/'shared_outer_splits.json')==read(root/'configs/experiments/tabpfn35_native_20261028/shared_outer_splits.json')
from scripts.reproduction.tabpfn35_record_validation_20261028.budget_contract import expected_completion,validate_limits
expected=expected_completion(read(root/'configs/experiments'/tag/'planned_action_schedule.json'),read(out/'call_ledger.json'),['synthetic_T'],3);lim=read(root/'configs/experiments'/tag/'limits.json');validate_limits(expected,{'contexts_attempted':lim['contexts_cap'],'predicts_attempted':lim['predicts_cap'],'logical_views_charged':lim['logical_views_cap']})
tf=root/'reports/tabpfn35_native_20261028/actions/synthetic_T';z=np.load(out/'synthetic_inputs.npz');idx=np.load(tf/'input_indices_and_truth.npz');assert np.array_equal(idx['truth'],z['labels'][z['query']])
for variant in ['original','single','changed']:
 a=np.load(tf/variant/'prediction.npz');assert np.allclose(a['raw_views'].mean(0),a['prediction'],atol=1e-5,rtol=1e-5);assert read(tf/variant/'forward_precision_actual.json')['training_snapshot_unchanged']
(out/'actions').mkdir(exist_ok=True);shutil.copytree(tf,out/'actions/synthetic_T')
for name,path in [('original_P',root/'reports/tabpfn35_native_20261028/actions/synthetic_P'),('recovery1_P',old/'actions/synthetic_P')]:shutil.copytree(path,out/'historical_failed_actions'/name)
(out/'reuse_admission.json').write_text(json.dumps({'status':'PASS_EXACT_ACCEPTED_T_AND_TWO_HISTORICAL_FAILURES','T_source':str(tf),'inherited_ledger':read(out/'call_ledger.json'),'expected_completion':expected,'additional_model_calls':0,'old_P_predictions_not_reclassified_as_passed':True},indent=2)+'\n')
raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,name,uuid,memory.total,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True);cols=[x.strip() for x in next(line for line in raw.splitlines() if line.split(',')[0].strip()=='1').split(',')];free=float(cols[4])/1024;v={'time_unix':time.time(),'GPU_csv':raw,'selected_physical_GPU':1,'selected_free_GiB':free,'available_RAM_GiB':psutil.virtual_memory().available/2**30,'status':'PASS' if free>=16 and psutil.virtual_memory().available/2**30>=24 else 'RESOURCE_BLOCK','models_not_yet_called':True};(out/'prelaunch_resource_admission.json').write_text(json.dumps(v,indent=2)+'\n');assert v['status']=='PASS'
p=root/'configs/experiments'/tag/'frozen_plan.json';plan=read(p);plan['admitted_hardware']={'name':cols[1],'uuid':cols[2],'physical_GPU_index':1,'admitted_unix':time.time(),'total_MiB':float(cols[3]),'free_GiB_at_admission':free};p.write_text(json.dumps(plan,ensure_ascii=False,indent=2)+'\n');print(json.dumps(v));print(json.dumps({'expected':expected,'actual_hardware':plan['admitted_hardware']}))
