"""Deploy, launch once and recover the complete independent workspace."""
import argparse
import base64
import json
from pathlib import Path
import shlex
import sys
import tarfile
import time
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/'tools'))
from sync_remote import connect,_mkdirs
TAG='one_shot_1000_predict_gain_v2_20261031';V1='one_shot_1000_design_v1_20261030'
REMOTE='/home/hzeng/project/FAD_ONE_SHOT_1000_PREDICT_GAIN_V2_20261031'
PY='/home/hzeng/envs/tabicl_round15_feasibility_20261026/bin/python'
OUT=ROOT/'reports'/TAG;CFG=ROOT/'configs/experiments'/TAG;EVIDENCE=ROOT/'evidence'/TAG

def run(client,command,timeout=60):
    _,stdout,stderr=client.exec_command(command,timeout=timeout)
    output=stdout.read().decode('utf-8','replace');error=stderr.read().decode('utf-8','replace');rc=stdout.channel.recv_exit_status()
    if rc:raise RuntimeError(f'remote exit {rc}: {output}\n{error}')
    return output
def python(client,source,timeout=60):
    payload=base64.b64encode(source.encode()).decode()
    return run(client,PY+' -B -c '+shlex.quote("import base64;exec(base64.b64decode('"+payload+"'))"),timeout)
def save(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

def main():
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['deploy','deploy-package','sync-prelaunch','cpu','launch','status','fetch']);args=parser.parse_args();client=connect()
    try:
        if args.mode=='deploy-package':
            python(client,"from pathlib import Path; r=Path("+repr(REMOTE)+"); assert not (r/'reports'/"+repr(TAG)+"/'supervisor_started.json').exists(); assert not (r/'reports'/"+repr(TAG)+"/'call_ledger.json').exists(); print('no model attempts')")
            files=[ROOT/'scripts/run_experiment.py',ROOT/'tests/test_predict_gain_v2_20261031.py',ROOT/'data/active_dataset.json',ROOT/'data/registry.csv',ROOT/'data/latest_20261021/dataset.csv',ROOT/'data/latest_20261021/reference.json']
            for folder in [ROOT/'scripts/reproduction'/TAG,CFG,OUT]:files.extend(p for p in folder.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc')
            files.extend(p for p in EVIDENCE.glob('*') if p.is_file() and p.suffix in ['.json','.py'])
            files.extend(ROOT/'reports'/V1/name for name in ['P_sources.json','candidates_1000.csv','R100_frozen.json','coverage_families.csv','mechanism_neighborhoods.csv','source_identity.json'])
            payload=EVIDENCE/'prelaunch_payload.tar.gz';assert not payload.exists()
            with tarfile.open(payload,'w:gz',compresslevel=6) as archive:
                for file in files:archive.add(file,arcname=file.relative_to(ROOT).as_posix(),recursive=False)
            print(json.dumps({'payload_bytes':payload.stat().st_size,'files':len(files),'stage':'prelaunch_transfer'}),flush=True)
            sftp=client.open_sftp();remote_archive=REMOTE+'/prelaunch_payload.tar.gz';sftp.put(str(payload),remote_archive);sftp.close()
            code="""from pathlib import Path
import json,tarfile,os,subprocess,time,psutil
r=Path(REMOTE);o=r/'reports'/TAG
with tarfile.open(r/'prelaunch_payload.tar.gz') as archive:
 for member in archive:
  assert (r/member.name).resolve().is_relative_to(r.resolve()) and member.isfile();archive.extract(member,r)
value={'admitted_unix':time.time(),'load_average':os.getloadavg(),'CPU_count':os.cpu_count(),'available_RAM_GiB':psutil.virtual_memory().available/2**30,'disk_free_GiB':psutil.disk_usage(r).free/2**30,
'GPU':subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,name,memory.total,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True),
'GPU_processes':subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,gpu_uuid,used_memory','--format=csv,noheader,nounits'],text=True)}
line=[v for v in value['GPU'].splitlines() if v.startswith('1,')][0];parts=[v.strip() for v in line.split(',')]
assert parts[1]=='GPU-2e4908ce-34eb-30fe-81e0-225de72fe8f2' and float(parts[4])/1024>10
assert len(value['GPU_processes'].strip().splitlines())<7
(o/'execution_resource_manifest.json').write_text(json.dumps(value,indent=2));print(json.dumps(value))
""".replace('REMOTE',repr(REMOTE)).replace('TAG',repr(TAG))
            value=json.loads(python(client,code,120));save(EVIDENCE/'remote_admission.json',value);print(json.dumps(value))
        elif args.mode=='deploy':
            result=python(client,"from pathlib import Path; assert not Path("+repr(REMOTE)+").exists(),'prior_v2_workspace_exists'; print('new independent workspace')")
            sftp=client.open_sftp();paths=[ROOT/'scripts/run_experiment.py',ROOT/'tests/test_predict_gain_v2_20261031.py',ROOT/'data/active_dataset.json',ROOT/'data/registry.csv',ROOT/'data/latest_20261021/dataset.csv',ROOT/'data/latest_20261021/reference.json']
            for folder in [ROOT/'scripts/reproduction'/TAG,CFG,OUT,EVIDENCE]:
                paths.extend(p for p in folder.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc')
            for name in ['P_sources.json','candidates_1000.csv','R100_frozen.json','coverage_families.csv','mechanism_neighborhoods.csv','source_identity.json']:
                paths.append(ROOT/'reports'/V1/name)
            for path in paths:
                target=REMOTE+'/'+path.relative_to(ROOT).as_posix();_mkdirs(sftp,target.rsplit('/',1)[0]);sftp.put(str(path),target)
            sftp.close()
            code="""import json,os,subprocess,time,psutil
from pathlib import Path
r=Path(REMOTE);o=r/'reports'/TAG
value={'admitted_unix':time.time(),'load_average':os.getloadavg(),'CPU_count':os.cpu_count(),'available_RAM_GiB':psutil.virtual_memory().available/2**30,'disk_free_GiB':psutil.disk_usage(r).free/2**30,
'GPU':subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,name,memory.total,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True),
'GPU_processes':subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,gpu_uuid,used_memory','--format=csv,noheader,nounits'],text=True)}
line=[v for v in value['GPU'].splitlines() if v.startswith('1,')][0];parts=[v.strip() for v in line.split(',')]
assert parts[1]=='GPU-2e4908ce-34eb-30fe-81e0-225de72fe8f2';assert float(parts[4])/1024>10
assert len(value['GPU_processes'].strip().splitlines())<7
(o/'execution_resource_manifest.json').write_text(json.dumps(value,indent=2));print(json.dumps(value))
""".replace('REMOTE',repr(REMOTE)).replace('TAG',repr(TAG))
            value=json.loads(python(client,code));save(EVIDENCE/'remote_admission.json',value);print(json.dumps(value))
        elif args.mode=='sync-prelaunch':
            python(client,"from pathlib import Path; assert not (Path("+repr(REMOTE)+")/'reports'/"+repr(TAG)+"/'supervisor_started.json').exists(); print('prelaunch')")
            sftp=client.open_sftp()
            for path in list((ROOT/'scripts/reproduction'/TAG).glob('*.py'))+[ROOT/'tests/test_predict_gain_v2_20261031.py',EVIDENCE/'additional_CPU_contracts.json',CFG/'implementation_conventions.json',CFG/'budget_derivation.json']:
                target=REMOTE+'/'+path.relative_to(ROOT).as_posix();_mkdirs(sftp,target.rsplit('/',1)[0]);sftp.put(str(path),target)
            sftp.close();print('Prelaunch source synchronized; no model attempts')
        elif args.mode=='cpu':
            command='cd '+shlex.quote(REMOTE)+' && OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 '+PY+' -B tests/test_predict_gain_v2_20261031.py'
            print(run(client,command,180))
            code="from pathlib import Path; import shutil,json; r=Path("+repr(REMOTE)+"); src=r/'evidence'/"+repr(TAG)+"/'CPU_RULE_TESTS.json'; target=r/'reports'/"+repr(TAG)+"/'remote_CPU_RULE_TESTS_PASS.json'; assert json.loads(src.read_text())['status']=='PASS_CPU_RULES'; shutil.copyfile(src,target); print('PASS_CPU_RULES')"
            print(python(client,code));sftp=client.open_sftp();sftp.get(REMOTE+'/reports/'+TAG+'/remote_CPU_RULE_TESTS_PASS.json',str(EVIDENCE/'remote_CPU_RULE_TESTS_PASS.json'));sftp.close()
        elif args.mode=='launch':
            assert (EVIDENCE/'remote_CPU_RULE_TESTS_PASS.json').exists()
            code="""from pathlib import Path
import json,subprocess,time,hashlib
r=Path(REMOTE);tag=TAG;o=r/'reports'/tag;p=json.loads((r/'configs/experiments'/tag/'frozen_plan.json').read_text())
assert not (o/'supervisor_started.json').exists() and not (o/'launch_receipt.json').exists()
assert time.time()<p['task_deadline_unix']
source={str(f.relative_to(r)):hashlib.sha256(f.read_bytes()).hexdigest() for f in (r/'scripts/reproduction'/tag).glob('*.py')}
(o/'prelaunch_source_manifest.json').write_text(json.dumps(source,indent=2))
log=open(o/'supervisor_console.log','x')
command=['nohup',PYTHON,'-B','scripts/reproduction/'+tag+'/supervisor.py']
process=subprocess.Popen(command,cwd=r,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True)
receipt={'pid':process.pid,'launched_unix':time.time(),'command':command,'deadline_unix':p['task_deadline_unix']}
(o/'launch_receipt.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt))
""".replace('REMOTE',repr(REMOTE)).replace('TAG',repr(TAG)).replace('PYTHON',repr(PY))
            value=json.loads(python(client,code));save(EVIDENCE/'launch_receipt.json',value);print(json.dumps(value))
        elif args.mode=='status':
            code="""from pathlib import Path
import json,time
o=Path(REMOTE)/'reports'/TAG;value={'sample_unix':time.time()}
for name in ['progress.json','call_ledger.json','resource_progress.json','development_decision.json','confirmation_decision.json','READY_FOR_REVIEW.json','SUPERVISOR_FAILED.json','development_FAILED.json','confirmation_FAILED.json','candidates_FAILED.json','delivery_receipt.json']:
 p=o/name
 if p.exists():value[name]=json.loads(p.read_text())
for name in ['supervisor_console.log','development_runner_console.log','confirmation_runner_console.log','candidates_runner_console.log']:
 p=o/name
 if p.exists():value[name]=p.read_text()[-1200:]
print(json.dumps(value))
""".replace('REMOTE',repr(REMOTE)).replace('TAG',repr(TAG))
            print(python(client,code))
        else:
            code="""from pathlib import Path
import json,tarfile
r=Path(REMOTE);tag=TAG;o=r/'reports'/tag
assert (o/'delivery_receipt.json').exists() or (o/'SUPERVISOR_FAILED.json').exists()
archive=r/(tag+'_delivery.tar.gz');assert not archive.exists()
groups=['reports/'+tag,'configs/experiments/'+tag,'scripts/reproduction/'+tag,'evidence/'+tag,'runs/'+tag,'runs/'+tag+'_development','runs/'+tag+'_confirmation']
inventory=[]
with tarfile.open(archive,'w:gz',compresslevel=1) as tar:
 for group in groups:
  for f in (r/group).rglob('*'):
   if f.is_file() and f.suffix not in ['.pyc','.uint8']:
    tar.add(f,arcname=f.relative_to(r).as_posix(),recursive=False);inventory.append({'path':f.relative_to(r).as_posix(),'bytes':f.stat().st_size})
print(json.dumps({'archive':str(archive),'archive_bytes':archive.stat().st_size,'files':inventory}))
""".replace('REMOTE',repr(REMOTE)).replace('TAG',repr(TAG))
            value=json.loads(python(client,code,1800));save(EVIDENCE/'remote_delivery_inventory.json',value)
            target=EVIDENCE/'delivery.tar.gz';assert not target.exists();sftp=client.open_sftp();sftp.get(value['archive'],str(target));sftp.close()
            assert target.stat().st_size==value['archive_bytes'];destination=EVIDENCE/'recovered';destination.mkdir(exist_ok=False)
            with tarfile.open(target) as archive:
                for member in archive:
                    path=(destination/member.name).resolve();assert path.is_relative_to(destination.resolve()) and member.isfile();archive.extract(member,destination)
            for member in value['files']:assert (destination/member['path']).stat().st_size==member['bytes']
            print(json.dumps({'archive':str(target),'recovered':str(destination),'files':len(value['files']),'model_calls_added':0}))
    finally:client.close()

if __name__=='__main__':main()
