"""Deploy, observe and recover the authorized serial Jenga comparison."""
import argparse
import base64
import json
from pathlib import Path
import shlex
import shutil
import tarfile
import time

from rna_vns_ils_remote_20261102 import connect,command
import spearman_pb_localrank_remote_20261109_r1 as previous

ROOT=Path(__file__).resolve().parents[1]
TAG='spearman_jenga_20261110_r1'
REMOTE='/home/hzeng/project/FAD_SPEARMAN_JENGA_20261110_R1'
PYTHON='/home/hzeng/envs/tabpfn35_native_20261028/bin/python'
GPU='GPU-2e4908ce-34eb-30fe-81e0-225de72fe8f2'
BASE='/home/hzeng/project/FAD_SPEARMAN_SEQUENCE_RESEARCH_20261109_R1/external/spearman_sequence_research_20261109_r1'
EPIK=BASE+'/epik-08b5755779b27f307a0ed5ee5c2a1e9c4beb71ad'
ENV=dict(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',
         TOKENIZERS_PARALLELISM='false',HF_HUB_OFFLINE='1',PYTHONUNBUFFERED='1',
         PYTHONPATH=BASE+'/deps:'+EPIK+':'+REMOTE)
EVIDENCE=ROOT/'evidence'/TAG


def write(path,value):
    previous.write(path,value)


def remote(client,source,timeout=60):
    scope=dict(REMOTE=REMOTE,TAG=TAG,PYTHON=PYTHON,GPU=GPU,ENV=ENV,EPIK=EPIK)
    script='\n'.join(k+'='+repr(v) for k,v in scope.items())+'\n'+source
    payload=base64.b64encode(script.encode()).decode()
    return command(client,PYTHON+' -B -c '+shlex.quote('import base64;exec(base64.b64decode('+repr(payload)+'))'),timeout)


def deploy(client):
    names=[n for n in previous.payload_paths() if not n.startswith('evidence/')]
    for prefix in ('scripts/reproduction','configs/experiments'):
        names += [p.relative_to(ROOT).as_posix() for p in (ROOT/prefix/TAG).rglob('*')
                  if p.is_file() and '__pycache__' not in p.parts]
    names += ['tools/spearman_jenga_remote_20261110_r1.py']
    names=sorted(set(names))
    EVIDENCE.mkdir(parents=True,exist_ok=True)
    payload=EVIDENCE/'deployment_payload.tar.gz'
    with tarfile.open(payload,'x:gz',compresslevel=1) as archive:
        for name in names:
            archive.add(ROOT/name,arcname=name,recursive=False)
        archive.add('C:/Users/mmc/.agents/skills/get-available-resources/scripts/detect_resources.py',
                    arcname='tools/detect_resources.py',recursive=False)
    remote(client,'from pathlib import Path\nassert not Path(REMOTE).exists()\nPath(REMOTE).mkdir()')
    with client.open_sftp() as sftp:
        sftp.put(str(payload),REMOTE+'/deployment_payload.tar.gz')
    value=json.loads(remote(client,'''from pathlib import Path
import tarfile,subprocess,os,json,time,psutil,shutil
r=Path(REMOTE)
with tarfile.open(r/'deployment_payload.tar.gz') as archive:
 for member in archive:
  assert member.isfile() and (r/member.name).resolve().is_relative_to(r)
  archive.extract(member,r)
out=r/'reports'/TAG;out.mkdir(parents=True)
env=dict(os.environ,**ENV,CUDA_VISIBLE_DEVICES='')
check=subprocess.run([PYTHON,'-B','tools/detect_resources.py','-o',str(out/'resources_before.json')],
 cwd=r,env=env,capture_output=True,text=True)
assert check.returncode==0,check.stderr
value=dict(time_unix=time.time(),workspace=REMOTE,available_RAM_GiB=psutil.virtual_memory().available/2**30,
 disk_free_GiB=shutil.disk_usage(r).free/2**30,load=os.getloadavg(),python=PYTHON,epik_path=EPIK,
 gpu=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,name,memory.total,memory.free,utilization.gpu',
 '--format=csv,noheader,nounits'],text=True),
 gpu_processes=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_gpu_memory',
 '--format=csv,noheader,nounits'],text=True))
(out/'deployment.json').write_text(json.dumps(value,indent=2))
print(json.dumps(value))
''',120))
    write(EVIDENCE/'deployment.json',dict(value,files=len(names)+1,bytes=payload.stat().st_size))
    print(json.dumps(value,ensure_ascii=False))


def cpu(client):
    result=remote(client,'''import os,subprocess,json
from pathlib import Path
r=Path(REMOTE);out=r/'reports'/TAG
assert not (out/'cpu_acceptance.json').exists()
env=dict(os.environ,**ENV,CUDA_VISIBLE_DEVICES='')
p=subprocess.run([PYTHON,'-B','-m','scripts.reproduction.'+TAG+'.cpu_check'],cwd=r,env=env,
 stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
(out/'CPU_console.log').write_text(p.stdout)
print(p.stdout)
assert p.returncode==0,'CPU acceptance failed'
''',180)
    write(EVIDENCE/'cpu_console.json',dict(stdout=result,model_calls=0))
    print(result)


def launch(client):
    result=json.loads(remote(client,'''import os,subprocess,json,time,psutil,shutil
from pathlib import Path
r=Path(REMOTE);out=r/'reports'/TAG
assert json.loads((out/'cpu_acceptance.json').read_text())['status']=='PASS'
assert not (out/'launch.json').exists() and not (out/'execution_started.json').exists()
assert not (r/'runs'/TAG).exists()
plan=json.loads((r/'configs/experiments'/TAG/'frozen_plan.json').read_text())
assert time.time()<plan['deadline_unix']
gpu=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,name,memory.total,memory.free,utilization.gpu',
 '--format=csv,noheader,nounits'],text=True)
selected=next([s.strip() for s in row.split(',')] for row in gpu.splitlines() if GPU in row)
active=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_gpu_memory',
 '--format=csv,noheader,nounits'],text=True)
assert selected[0]=='1' and '5090' in selected[2] and float(selected[4])>=28672
assert GPU not in active and len(active.strip().splitlines())<8
assert psutil.virtual_memory().available>=24*2**30 and shutil.disk_usage(r).free>=16*2**30
env=dict(os.environ,**ENV,CUDA_VISIBLE_DEVICES=GPU)
probe=subprocess.run([PYTHON,'-B','-c','import importlib.metadata as m;print(m.version("tabpfn"))'],
 env=env,capture_output=True,text=True)
assert probe.returncode==0 and probe.stdout.strip()=='9.0.0'
args=['nohup',PYTHON,'-B','scripts/run_experiment.py','configs/experiments/'+TAG+'/execute.json','--run-id',TAG]
with (out/'console.log').open('xb') as stream:
 p=subprocess.Popen(args,cwd=r,env=env,stdin=subprocess.DEVNULL,stdout=stream,
 stderr=subprocess.STDOUT,start_new_session=True)
value=dict(pid=p.pid,launch_unix=time.time(),command=args,workspace=REMOTE,GPU=GPU,
 original_started_unix=plan['started_unix'],deadline_unix=plan['deadline_unix'],
 model_stage_seconds=plan['model_stage_seconds'],gpu_before=gpu,other_processes=active)
(out/'launch.json').write_text(json.dumps(value,indent=2))
print(json.dumps(value))
'''))
    write(EVIDENCE/'launch.json',result)
    print(json.dumps(result,ensure_ascii=False))


def status(client):
    value=json.loads(remote(client,'''import json,time,psutil
from pathlib import Path
r=Path(REMOTE);out=r/'reports'/TAG
result=dict(time_unix=time.time(),markers=[n for n in ('DONE','FAILED') if (r/'runs'/TAG/n).exists()])
for name in ('progress','controller_budget','budget_admission','failure','decision','execution_complete','preflight_complete'):
 p=out/(name+'.json')
 if p.exists():result[name]=json.loads(p.read_text())
result['completed']={phase:len(list((out/'units'/phase).rglob('complete.json'))) for phase in ('preflight','development','repeat')}
result['calls']={p.stem:json.loads(p.read_text()) for p in out.glob('calls_*.json')}
logs=sorted((out/'logs').glob('*.log'),key=lambda p:p.stat().st_mtime,reverse=True)[:1]
for p in [out/'console.log',*logs]:
 if p.exists():
  with p.open('rb') as stream:
   stream.seek(max(0,p.stat().st_size-3500));result[p.name]=stream.read().decode('utf-8','replace')
p=out/'launch.json'
if p.exists():
 try:
  proc=psutil.Process(json.loads(p.read_text())['pid'])
  result['running']=TAG in ' '.join(proc.cmdline()) and proc.status()!='zombie'
 except psutil.NoSuchProcess:result['running']=False
print(json.dumps(result))
'''))
    write(EVIDENCE/'latest_status.json',value)
    compact={key:value[key] for key in ('time_unix','markers','completed','running','progress',
             'controller_budget','budget_admission','failure','decision') if key in value}
    if value['markers']==['FAILED']:
        compact['console']=value.get('console.log')
        compact['logs']={k:v for k,v in value.items() if k.endswith('.log')}
    print(json.dumps(compact,ensure_ascii=False))


def fetch(client):
    receipt=json.loads(remote(client,'''import tarfile,json
from pathlib import Path
r=Path(REMOTE)
assert any((r/'runs'/TAG/p).exists() for p in ('DONE','FAILED')),'Run still active'
archive=r/'delivery.tar.gz'
if not archive.exists():
 partial=archive.with_suffix('.part')
 with tarfile.open(partial,'x:gz',compresslevel=1) as stream:
  for prefix in ('reports','runs','configs/experiments','scripts/reproduction'):
   for p in (r/prefix/TAG).rglob('*'):
    if p.is_file() and '__pycache__' not in p.parts:
     stream.add(p,arcname=p.relative_to(r).as_posix(),recursive=False)
 partial.rename(archive)
print(json.dumps(dict(archive=str(archive),bytes=archive.stat().st_size)))
''',300))
    target=EVIDENCE/'delivery.tar.gz'
    start=time.perf_counter()
    if not target.exists():
        partial=target.with_suffix('.part')
        with client.open_sftp() as sftp,sftp.open(receipt['archive'],'rb') as src,partial.open('xb') as dest:
            for offset in range(0,receipt['bytes'],16*1024**2):
                end=min(offset+16*1024**2,receipt['bytes'])
                for chunk in src.readv([(i,min(1024**2,end-i)) for i in range(offset,end,1024**2)]):
                    dest.write(chunk)
        assert partial.stat().st_size==receipt['bytes']
        partial.rename(target)
    assert target.stat().st_size==receipt['bytes']
    saved=EVIDENCE/'recovered'
    saved.mkdir(exist_ok=False)
    count,total=0,0
    with tarfile.open(target) as archive:
        for member in archive:
            assert member.isfile() and (saved/member.name).resolve().is_relative_to(saved.resolve())
            archive.extract(member,saved)
            dest=ROOT/member.name
            if not dest.exists():
                dest.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(saved/member.name,dest)
            else:
                assert dest.read_bytes()==(saved/member.name).read_bytes(),member.name
            count+=1
            total+=member.size
    write(EVIDENCE/'delivery_receipt.json',dict(receipt,files=count,uncompressed_bytes=total,
          recovery_seconds=time.perf_counter()-start,status='COMPLETE'))
    print(json.dumps(dict(files=count,bytes=total,status='COMPLETE')))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('actions',nargs='+',choices=('deploy','cpu','launch','status','fetch'))
    args=parser.parse_args()
    with connect() as client:
        for action in args.actions:
            globals()[action](client)
