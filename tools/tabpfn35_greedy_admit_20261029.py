from pathlib import Path
import json,time,subprocess,psutil,importlib.metadata as md
root=Path('/home/hzeng/project/FAD_REFRESH_20261021');tag='tabpfn35_vs_tabicl_greedy_20261029';cfg=root/'configs/experiments'/tag;out=root/'reports'/tag;read=lambda p:json.loads(p.read_text());plan=read(cfg/'frozen_plan.json');limits=read(cfg/'limits.json')
assert not (out/'call_ledger.json').exists() and not list((root/'runs').glob(tag+'*'))
assert read(out/'execution_preparation/cpu_environment_verification/execution_receipt.json')['status']=='PASS_ORIGINAL_LINUX_ENVIRONMENT_AND_CONTROLLER'
raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,name,memory.total,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True);rows=[line.split(', ') for line in raw.strip().splitlines()];candidates=[r for r in rows if float(r[4])>=8192 and float(r[5])<=10];assert candidates,raw
r=next((r for r in candidates if r[0]=='1'),candidates[0]);assert psutil.virtual_memory().available>=24*2**30 and psutil.disk_usage(root).free>=40*2**30
plan['physical_GPU_index']=int(r[0]);plan['admitted_hardware']={'name':r[2],'uuid':r[1],'physical_GPU_index':int(r[0]),'free_GiB_at_admission':float(r[4])/1024,'utilization_at_admission':float(r[5]),'admitted_unix':time.time()}
assert time.time()<limits['original_deadline_unix'];(cfg/'frozen_plan.json').write_text(json.dumps(plan,indent=2)+'\n');(out/'execution_preparation/admission.json').write_text(json.dumps({'status':'PASS_SINGLE_GPU_ADMISSION','hardware':plan['admitted_hardware'],'RAM_available_GiB':psutil.virtual_memory().available/2**30,'remote_disk_free_GiB':psutil.disk_usage(root).free/2**30,'no_jobs_terminated':True,'new_model_calls':0},indent=2)+'\n')
print(json.dumps(plan['admitted_hardware']))
