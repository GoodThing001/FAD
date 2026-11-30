from pathlib import Path
import subprocess,json,time,psutil
root=Path('/home/hzeng/project/FAD_REFRESH_20261021');out=root/'reports/tabpfn35_native_20261028'
raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,name,memory.total,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True)
processes=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv,noheader,nounits'],text=True)
line=next(v for v in raw.strip().splitlines() if v.split(',')[0].strip()=='1');free=float(line.split(',')[3])/1024
runs=list((root/'runs').glob('tabpfn35_native_20261028*'))
v={'time_unix':time.time(),'GPU_csv':raw,'GPU_processes':processes,'selected_physical_GPU':1,'selected_free_GiB':free,'RAM_available_GiB':psutil.virtual_memory().available/2**30,'free_disk_GiB':psutil.disk_usage(root).free/2**30,'existing_runs':[p.name for p in runs],'model_calls':0,'status':'PASS' if free>=16 and psutil.virtual_memory().available/2**30>=24 and psutil.disk_usage(root).free/2**30>=10 and not runs else 'RESOURCE_OR_RUN_CONFLICT'}
(out/'prelaunch_resource_admission.json').write_text(json.dumps(v,indent=2)+'\n');print(json.dumps(v));assert v['status']=='PASS'
