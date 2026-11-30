"""Deploy and run the authorized VNS/ILS task in an isolated RTX 5090 workspace."""
import argparse
import base64
import json
from pathlib import Path
import shlex
import sys
import tarfile
import time
import warnings

warnings.filterwarnings('ignore', category=DeprecationWarning)
from sync_remote import connect

ROOT = Path(__file__).resolve().parents[1]
TAG = 'rna_vns_ils_1000_20261102'
REMOTE = '/home/hzeng/project/FAD_VNS_ILS_20261102'
IDENTITY = '/home/hzeng/project/FAD_REFRESH_20261021'
PYTHON = '/home/hzeng/envs/tabicl_round15_feasibility_20261026/bin/python'
GPU = 'GPU-2e4908ce-34eb-30fe-81e0-225de72fe8f2'
CPU_RUN = 'rna_vns_ils_CPU_5090_20261102'
EVIDENCE = ROOT / 'evidence/rna_vns_ils_execution_20261102'


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write('\n')


def command(client, text, timeout=60):
    _, stdout, stderr = client.exec_command(text, timeout=timeout)
    output = stdout.read().decode('utf-8', 'replace')
    error = stderr.read().decode('utf-8', 'replace')
    result = stdout.channel.recv_exit_status()
    if result:
        raise RuntimeError(f'Remote exit {result}\n{output}\n{error}')
    return output


def python(client, source, timeout=60):
    payload = base64.b64encode(source.encode('utf-8')).decode('ascii')
    return command(client, PYTHON+' -B -c '+shlex.quote('import base64;exec(base64.b64decode('+repr(payload)+'))'), timeout)


def deploy(client):
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    python(client, 'from pathlib import Path; assert not Path('+repr(REMOTE)+').exists(), "workspace already exists"; print("NEW_WORKSPACE")')
    paths = [ROOT/'scripts/run_experiment.py', ROOT/'tests/test_rna_vns_ils_20261102.py']
    for folder in ['scripts/reproduction/rna_vns_ils_20261102', 'configs/experiments/rna_vns_ils_20261102']:
        paths.extend(p for p in (ROOT/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    paths += [ROOT/name for name in ['data/active_dataset.json', 'data/registry.csv',
              'data/latest_20261021/dataset.csv', 'data/latest_20261021/reference.json',
              'reports/one_shot_1000_design_v1_20261030/candidates_1000.csv',
              'reports/rna_vns_ils_plan_20261102/cpu_preflight/pre_anchor_candidates.csv']]
    baseline = ROOT/'evidence/rna_vns_ils_impl_20261102/baseline'
    paths += [ROOT/name for name in json.loads((baseline/'files.json').read_text(encoding='utf-8'))]
    paths += list(baseline.glob('*'))
    paths = sorted(set(paths))
    payload = EVIDENCE/'deployment_payload.tar.gz'
    with tarfile.open(payload, 'x:gz', compresslevel=6) as archive:
        for path in paths:
            archive.add(path, arcname=path.relative_to(ROOT).as_posix(), recursive=False)
        detector = Path('C:/Users/mmc/.agents/skills/get-available-resources/scripts/detect_resources.py')
        archive.add(detector, arcname='tools/detect_resources_20261102.py', recursive=False)
    python(client, 'from pathlib import Path; Path('+repr(REMOTE)+').mkdir(parents=True, exist_ok=False)')
    with client.open_sftp() as sftp:
        sftp.put(str(payload), REMOTE+'/deployment_payload.tar.gz')
    source = '''from pathlib import Path
import json,tarfile,subprocess,os,time,psutil
r=Path(REMOTE)
with tarfile.open(r/'deployment_payload.tar.gz') as archive:
 for member in archive:
  assert member.isfile() and (r/member.name).resolve().is_relative_to(r.resolve())
  archive.extract(member,r)
cfg=r/'configs/experiments/rna_vns_ils_20261102'
value=json.loads((cfg/'generate.json').read_text());value['arguments']['identity-root']=IDENTITY
(cfg/'generate_5090.json').write_text(json.dumps(value,indent=2)+'\\n')
e=r/'evidence/rna_vns_ils_execution_20261102';e.mkdir(parents=True)
detected=subprocess.run([PYTHON,'-B','tools/detect_resources_20261102.py','--output',str(e/'resources.json')],cwd=r,text=True,capture_output=True)
assert detected.returncode==0,detected.stderr
result={'hostname':os.uname().nodename,'CPU_count':os.cpu_count(),'load':os.getloadavg(),'available_RAM_GiB':psutil.virtual_memory().available/2**30,'disk_free_GiB':psutil.disk_usage(r).free/2**30,'GPU':subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,name,memory.total,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True),'selected_GPU_uuid':GPU,'python':PYTHON,'workspace':str(r),'resource_detector_returncode':detected.returncode,'admission_unix':time.time()}
(e/'admission.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result))
'''
    source = '\n'.join(name+'='+repr(value) for name,value in [('REMOTE',REMOTE), ('IDENTITY',IDENTITY), ('PYTHON',PYTHON), ('GPU',GPU)])+'\n'+source
    result = json.loads(python(client, source, 90))
    write(EVIDENCE/'deployment_receipt.json', {'files':len(paths)+1, 'payload_bytes':payload.stat().st_size, **result})
    print(json.dumps(result, ensure_ascii=False))


def cpu(client):
    text = 'cd '+shlex.quote(REMOTE)+' && OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= '+PYTHON+' -B scripts/run_experiment.py configs/experiments/rna_vns_ils_20261102/cpu_tests.json --run-id '+CPU_RUN
    result = command(client, text, 180)
    write(EVIDENCE/'remote_CPU_console.json', {'stdout':result,'model_calls_added':0})
    print(result)
    text = 'cd '+shlex.quote(REMOTE)+' && '+PYTHON+' -B -m scripts.reproduction.rna_vns_ils_20261102.preflight --identity-root '+shlex.quote(IDENTITY)
    result = json.loads(command(client, text, 90))
    write(EVIDENCE/'remote_environment_preflight.json', result)
    print(json.dumps(result, ensure_ascii=False))


def launch(client):
    source = '''from pathlib import Path
import json,os,subprocess,time,hashlib
r=Path(REMOTE);e=r/'evidence/rna_vns_ils_execution_20261102'
assert (r/'runs'/CPU_RUN/'DONE').is_file()
cpu=json.loads((r/'runs'/CPU_RUN/'cpu_evidence/CPU_tests.json').read_text())
assert cpu['success'] and cpu['tests']==30 and cpu['model_calls_added']==0
assert json.loads((r/'runs'/CPU_RUN/'cpu_evidence/independent_audit.json').read_text())['status']=='PASS_INDEPENDENT_CPU_FIXTURE_AUDIT'
manifest=json.loads((r/'runs'/CPU_RUN/'run_manifest.json').read_text())
for path in (r/'scripts/reproduction/rna_vns_ils_20261102').glob('*.py'):
 assert hashlib.sha256(path.read_bytes()).hexdigest()==manifest['source_manifest']['files'][str(path.relative_to(r))]
assert not (r/'reports'/TAG/'started.json').exists()
assert not (r/'runs'/TAG).exists()
gpu=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,name,memory.total,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True)
line=next(line for line in gpu.splitlines() if line.startswith(GPU))
parts=[part.strip() for part in line.split(',')]
assert '5090' in parts[1] and float(parts[3])>8192
with (e/'launch_authorization.json').open('x') as f:
 json.dump({'authorized_unix':time.time(),'GPU_uuid':GPU,'budget':{'loads':1,'contexts':1,'predicts':599,'views':4792,'model_hours':6,'task_hours':24},'preserve_v2':True,'measurement_submission':False},f,indent=2)
env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=GPU,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_MAX_THREADS='1',PYTHONUNBUFFERED='1')
command=['nohup',PYTHON,'-B','scripts/run_experiment.py','configs/experiments/rna_vns_ils_20261102/generate_5090.json','--run-id',TAG]
with (e/'runner_console.log').open('x') as log:
 process=subprocess.Popen(command,cwd=r,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True)
value={'pid':process.pid,'command':command,'launched_unix':time.time(),'GPU_uuid':GPU,'workspace':str(r)}
(e/'launch_receipt.json').write_text(json.dumps(value,indent=2))
print(json.dumps(value))
'''
    source='\n'.join(name+'='+repr(value) for name,value in [('REMOTE',REMOTE),('CPU_RUN',CPU_RUN),('TAG',TAG),('PYTHON',PYTHON),('GPU',GPU)])+'\n'+source
    value=json.loads(python(client,source))
    write(EVIDENCE/'launch_receipt.json',value)
    print(json.dumps(value,ensure_ascii=False))


def status(client):
    source='''from pathlib import Path
import json,time,subprocess,psutil
r=Path(REMOTE);o=r/'reports'/TAG;result={'sample_unix':time.time()}
for name in ['started.json','call_ledger.json','model_complete.json','progress.json','development_paired.json','confirmation_paired.json','prospective_summary.json','main/manifest.json','independent_audit.json','independent_audit_cached.json','CPU_audit_completion_transition.json','cpu_finalization_costs.json','FAILED.json','READY_FOR_REVIEW.json','costs.json']:
 p=o/name
 if p.is_file():result[name]=json.loads(p.read_text())
for name in ['PARKED','FAILED','DONE']:
 p=r/'runs'/TAG/name
 if p.is_file():result['runner_marker']={name:json.loads(p.read_text())}
for name in ['PARKED','FAILED','DONE']:
 p=r/'runs'/(TAG+'_cpu_finalize')/name
 if p.is_file():result['CPU_completion_marker']={name:json.loads(p.read_text())}
for name,p in [('console',r/'evidence/rna_vns_ils_execution_20261102/runner_console.log'),('model_log',o/'model_worker.log')]:
 if p.is_file():result[name]=p.read_text(errors='replace')[-1800:]
p=r/'evidence/rna_vns_ils_execution_20261102/cpu_completion_console.log'
if p.is_file():result['CPU_completion_console']=p.read_text(errors='replace')[-1800:]
if 'started.json' in result and 'runner_marker' not in result:
 try:
  process=psutil.Process(result['started.json']['pid'])
  current=[str(Path(f.path).relative_to(o)) for f in process.open_files() if str(o) in f.path and f.path.endswith('queries.npz')]
  result['CPU_current_query_record']=current[-1:] or None
  result['controller_CPU_seconds']=sum(process.cpu_times()[:2])
 except psutil.NoSuchProcess:
  result['controller_exited']=True
result['GPUs']=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
print(json.dumps(result))
'''
    source='REMOTE='+repr(REMOTE)+'\nTAG='+repr(TAG)+'\n'+source
    print(python(client,source))


def fetch(client):
    source='''from pathlib import Path
import json,tarfile,time
r=Path(REMOTE);tag=TAG
assert any((r/'runs'/tag/name).is_file() for name in ['PARKED','FAILED'])
destination=r/(tag+'_delivery.tar.gz');assert not destination.exists()
groups=['reports/'+tag,'runs/'+tag,'runs/'+tag+'_cpu_finalize','runs/rna_vns_audit_cache_CPU_20261102','runs/'+CPU_RUN,'scripts/reproduction/rna_vns_ils_20261102','configs/experiments/rna_vns_ils_20261102','evidence/rna_vns_ils_execution_20261102']
inventory=[];cpu=time.process_time();wall=time.time()
with tarfile.open(destination,'w:gz',compresslevel=1) as archive:
 for group in groups:
  for path in (r/group).rglob('*'):
   if path.is_file() and path.suffix!='.pyc':
    archive.add(path,arcname=path.relative_to(r).as_posix(),recursive=False)
    inventory.append({'path':path.relative_to(r).as_posix(),'bytes':path.stat().st_size})
 for path in [r/'deployment_payload.tar.gz',r/'scripts/run_experiment.py',r/'tests/test_rna_vns_ils_20261102.py']:
  archive.add(path,arcname=path.relative_to(r).as_posix(),recursive=False)
  inventory.append({'path':path.relative_to(r).as_posix(),'bytes':path.stat().st_size})
result={'archive':str(destination),'archive_bytes':destination.stat().st_size,'files':inventory,'packaging_CPU_seconds':time.process_time()-cpu,'packaging_wall_seconds':time.time()-wall}
print(json.dumps(result))
'''
    source='REMOTE='+repr(REMOTE)+'\nTAG='+repr(TAG)+'\nCPU_RUN='+repr(CPU_RUN)+'\n'+source
    result=json.loads(python(client,source,1800))
    write(EVIDENCE/'remote_archive_inventory.json',result)
    target=EVIDENCE/'delivery.tar.gz.part'
    assert not target.exists()
    started,cpu=time.time(),time.process_time()
    with client.open_sftp() as sftp:
        with sftp.open(result['archive'],'rb') as remote, target.open('xb') as output:
            for begin in range(0,result['archive_bytes'],16*1024*1024):
                end=min(result['archive_bytes'],begin+16*1024*1024)
                chunks=[(offset,min(1024*1024,end-offset)) for offset in range(begin,end,1024*1024)]
                for part in remote.readv(chunks):
                    output.write(part)
    assert target.stat().st_size==result['archive_bytes']
    completed=EVIDENCE/'delivery.tar.gz'
    assert not completed.exists()
    target.rename(completed)
    recovered=EVIDENCE/'recovered';recovered.mkdir(exist_ok=False)
    with tarfile.open(completed) as archive:
        for member in archive:
            assert member.isfile() and (recovered/member.name).resolve().is_relative_to(recovered.resolve())
            archive.extract(member,recovered)
    for row in result['files']:
        assert (recovered/row['path']).stat().st_size==row['bytes']
    write(EVIDENCE/'recovery_receipt.json',{'archive':str(completed),'files':len(result['files']),
        'transfer_and_extract_wall_seconds':time.time()-started,'local_self_CPU_seconds':time.process_time()-cpu,
        'model_calls_added':0})
    print(json.dumps({'recovered':str(recovered),'files':len(result['files']),'archive_bytes':result['archive_bytes']}))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['deploy','cpu','launch','status','fetch'])
    args=parser.parse_args()
    client=connect()
    try:
        globals()[args.mode](client)
    finally:
        client.close()


if __name__=='__main__':
    main()
