"""Stage, launch and recover the authorized isolated 5090 sequence experiment."""
import argparse
import json
from pathlib import Path
import shutil
import tarfile
import time

from rna_vns_ils_remote_20261102 import connect, command
import spearman_pb_localrank_remote_20261109_r1 as previous

ROOT = Path(__file__).resolve().parents[1]
TAG = 'spearman_sequence_research_20261109_r1'
REMOTE = '/home/hzeng/project/FAD_SPEARMAN_SEQUENCE_RESEARCH_20261109_R1'
ASSETS = 'external/' + TAG
PYTHON = '/home/hzeng/envs/tabpfn35_native_20261028/bin/python'
EPIK = 'epik-08b5755779b27f307a0ed5ee5c2a1e9c4beb71ad'
GPU = previous.GPU
EVIDENCE = ROOT/'evidence'/TAG

ENV = (f'OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 '
       f'NUMEXPR_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 '
       f'PYTHONPATH={REMOTE}/{ASSETS}/deps:{REMOTE}/{ASSETS}/{EPIK}:{REMOTE}')

previous.REMOTE = REMOTE
previous.TAG = TAG
previous.EVIDENCE = EVIDENCE
previous.PYTHON = PYTHON
RUN_ID = TAG+'_env1'


def remote(client, source, timeout=60):
    return previous.run(client, 'ASSETS='+repr(ASSETS)+'\nRUN_ID='+repr(RUN_ID)+'\n'+source, timeout)


def assets(client):
    detector = Path('C:/Users/mmc/.agents/skills/get-available-resources/scripts/detect_resources.py')
    print(remote(client, '''from pathlib import Path
import shutil
r=Path(REMOTE)
assert not r.exists()
assert shutil.disk_usage(r.parent).free >= 20*2**30, 'Insufficient disk for caches and delivery'
(r/ASSETS/'structRFM').mkdir(parents=True)
(r/ASSETS/'packages').mkdir()
(r/'tools').mkdir()
(r/'evidence'/TAG).mkdir(parents=True)
print('Isolated workspace created')
'''))
    files = ['config.json','tokenizer.json','tokenizer_config.json','special_tokens_map.json','model.safetensors']
    paths = [f'{ASSETS}/structRFM/{name}' for name in files] + [ASSETS+'/epik.tar.gz']
    paths += [p.relative_to(ROOT).as_posix() for p in sorted((ROOT/ASSETS/'packages').iterdir()) if p.is_file()]
    with client.open_sftp() as sftp:
        for name in paths:
            sftp.put(str(ROOT/name),REMOTE+'/'+name+'.part')
            sftp.rename(REMOTE+'/'+name+'.part',REMOTE+'/'+name)
        sftp.put(str(detector),REMOTE+'/tools/detect_resources.py')
    print(command(client, f'cd {REMOTE} && {ENV} {PYTHON} -B tools/detect_resources.py '
          f'-o evidence/{TAG}/resources.json && tar -xzf {ASSETS}/epik.tar.gz -C {ASSETS} && '
          f'{ENV} {PYTHON} -m pip install --no-index --no-deps --no-build-isolation '
          f'--target {ASSETS}/deps {ASSETS}/packages/*', 220))
    receipt = json.loads(remote(client, '''from pathlib import Path
import json,time
r=Path(REMOTE)
p=r/ASSETS/'structRFM/model.safetensors'
print(json.dumps({'remote':REMOTE,'asset_bytes':p.stat().st_size,'staged_unix':time.time()}))
'''))
    assert receipt['asset_bytes']==(ROOT/ASSETS/'structRFM/model.safetensors').stat().st_size
    previous.write(EVIDENCE/'asset_stage.json', receipt)


def deploy(client):
    previous.TAG = 'spearman_pb_localrank_20261109_r1'
    previous.CFG = ROOT/'configs/experiments'/previous.TAG
    names = [name for name in previous.payload_paths() if not name.startswith('evidence/')]
    previous.TAG = TAG
    for folder in ('configs/experiments','scripts/reproduction'):
        names += [p.relative_to(ROOT).as_posix() for p in (ROOT/folder/TAG).iterdir() if p.is_file()]
    names.append(f'tools/{Path(__file__).name}')
    EVIDENCE.mkdir(parents=True,exist_ok=True)
    archive = EVIDENCE/'source_payload.tar.gz'
    with tarfile.open(archive,'x:gz',compresslevel=1) as stream:
        for name in sorted(set(names)):
            stream.add(ROOT/name,arcname=name,recursive=False)
    with client.open_sftp() as sftp:
        sftp.put(str(archive), REMOTE+'/source_payload.tar.gz')
    print(remote(client, '''import tarfile
from pathlib import Path
r=Path(REMOTE)
assert not (r/'runs'/TAG).exists()
with tarfile.open(r/'source_payload.tar.gz') as stream:
 for member in stream:
  assert member.isfile() and (r/member.name).resolve().is_relative_to(r)
  assert not (r/member.name).exists(), member.name
  stream.extract(member,r)
print('Sources and allowlisted D0/N/identity inputs deployed')
'''))


def cpu(client):
    output = command(client, f'cd {REMOTE} && {ENV} CUDA_VISIBLE_DEVICES= '
                     f'{PYTHON} -X utf8 -B -m scripts.reproduction.{TAG}.cpu_check',180)
    print(output)


def launch(client):
    source = '''import json,os,shlex,shutil,subprocess,time
from pathlib import Path
import psutil
r=Path(REMOTE);out=r/'reports'/TAG
assert (out/'cpu_acceptance.json').is_file()
assert json.loads((out/'cpu_acceptance.json').read_text())['status']=='PASS'
assert not (out/'launch.json').exists() and not (r/'runs'/RUN_ID).exists()
plan=json.loads((r/'configs/experiments'/TAG/'frozen_plan.json').read_text())
assert time.time() < plan['deadline_unix']
gpus=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,name,memory.free','--format=csv,noheader,nounits'],text=True)
selected=next([v.strip() for v in line.split(',')] for line in gpus.splitlines() if GPU in line)
assert selected[0]=='1' and '5090' in selected[2] and float(selected[3])>=28672
assert psutil.virtual_memory().available>=24*2**30 and shutil.disk_usage(r).free>=16*2**30
active=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_gpu_memory','--format=csv,noheader,nounits'],text=True)
assert len({line.split(',')[1].strip() for line in active.splitlines() if ',' in line})<8
env=dict(os.environ,CUDA_VISIBLE_DEVICES=GPU,PYTHONUNBUFFERED='1')
env.update(dict(word.split('=',1) for word in shlex.split(ENV)))
version=subprocess.check_output([PYTHON,'-B','-c',
 'import importlib.metadata as m; print(m.version("tabpfn"))'],env=env,text=True).strip()
assert version==plan['TabPFN']['package_version'], version
args=['nohup',PYTHON,'-X','utf8','-B','scripts/run_experiment.py',
 'configs/experiments/'+TAG+'/execute.json','--run-id',RUN_ID]
with (out/'console.log').open('xb') as stream:
 proc=subprocess.Popen(args,cwd=r,env=env,stdout=stream,stderr=subprocess.STDOUT,
  stdin=subprocess.DEVNULL,start_new_session=True)
receipt=dict(pid=proc.pid,launch_unix=time.time(),workspace=REMOTE,GPU=GPU,
 other_GPU_processes=active,available_MiB=selected[3],command=args)
(out/'launch.json').write_text(json.dumps(receipt,indent=2))
print(json.dumps(receipt))
'''
    receipt = json.loads(remote(client,'ENV='+repr(ENV)+'\n'+source))
    previous.write(EVIDENCE/'launch_env1.json',receipt)
    print(json.dumps(receipt))


def repair_launch(client):
    print(remote(client, '''from pathlib import Path
import json,shutil
r=Path(REMOTE);out=r/'reports'/TAG;archive=r/'evidence'/TAG/'pre_model_environment_failure'
assert (r/'runs'/TAG/'FAILED').is_file() and not (r/'runs'/RUN_ID).exists()
assert "metadata.version('tabpfn')" in (out/'logs/synthetic.log').read_text()
assert json.loads((out/'calls_preflight.json').read_text())=={}
assert not list((out/'units').rglob('complete.json'))
out.rename(archive)
out.mkdir()
shutil.copyfile(archive/'cpu_acceptance.json',out/'cpu_acceptance.json')
shutil.copyfile(archive/'process_costs.json',out/'inherited_setup_costs.json')
print('Preserved failed launcher and inherited its stage time. Model attempts: 0.')
'''))
    name=f'scripts/reproduction/{TAG}/driver.py'
    with client.open_sftp() as s:
        s.put(str(ROOT/name),REMOTE+'/'+name+'.tmp')
        s.posix_rename(REMOTE+'/'+name+'.tmp',REMOTE+'/'+name)
    launch(client)


def status(client):
    source = '''from pathlib import Path
import json,time,psutil
r=Path(REMOTE);out=r/'reports'/TAG
result=dict(time_unix=time.time(),markers=[p for p in ('DONE','FAILED','NOT_COMPLETE') if (r/'runs'/RUN_ID/p).is_file()])
for name in ('launch','progress','controller_budget','budget_admission','failure','decision','execution_complete','preflight_complete'):
 path=out/(name+'.json')
 if path.is_file(): result[name]=json.loads(path.read_text())
result['completed']={stage:len(list((out/'units'/stage).rglob('complete.json')))
                     for stage in ('preflight','development','repeat','confirmation')}
result['call_counts']={p.stem:json.loads(p.read_text()) for p in out.glob('calls_*.json')}
logs=sorted((out/'logs').glob('*.log'),key=lambda p:p.stat().st_mtime,reverse=True)[:1]
for p in [out/'console.log',*logs]:
 if p.is_file():
  with p.open('rb') as stream:
   stream.seek(max(0,p.stat().st_size-4000)); result[p.name]=stream.read().decode('utf-8','replace')
if 'launch' in result:
 try:
  proc=psutil.Process(result['launch']['pid'])
  result['running']=TAG in ' '.join(proc.cmdline()) and proc.status()!='zombie'
 except psutil.NoSuchProcess: result['running']=False
print(json.dumps(result))
'''
    data = json.loads(remote(client,source))
    previous.write(EVIDENCE/'latest_status.json',data)
    print(json.dumps(data,ensure_ascii=False))


def fetch(client):
    source = '''from pathlib import Path
import json,tarfile
r=Path(REMOTE)
assert any((r/'runs'/RUN_ID/marker).is_file() for marker in ('DONE','FAILED')), 'Run still active'
archive=r/'sequence_delivery.tar.gz'
paths=[r/'reports'/TAG,r/'runs'/RUN_ID,r/'runs'/TAG,r/'configs/experiments'/TAG,
       r/'evidence'/TAG,r/'scripts/reproduction'/TAG]
if not archive.exists():
 partial=archive.with_suffix('.part')
 with tarfile.open(partial,'x:gz',compresslevel=1) as stream:
  for folder in paths:
   for p in folder.rglob('*'):
    relative=p.relative_to(r)
    if p.is_file() and not {'cache','cold_cache','__pycache__'} & set(relative.parts):
     stream.add(p,arcname=relative.as_posix(),recursive=False)
 partial.rename(archive)
print(json.dumps({'archive':str(archive),'bytes':archive.stat().st_size}))
'''
    receipt = json.loads(remote(client,source,300))
    target = EVIDENCE/'delivery.tar.gz'
    start = time.perf_counter()
    if not target.exists():
        partial = target.with_suffix('.part')
        with client.open_sftp() as sftp, sftp.open(receipt['archive'],'rb') as src, partial.open('xb') as dest:
            for offset in range(0,receipt['bytes'],16*1024**2):
                end = min(offset+16*1024**2,receipt['bytes'])
                for block in src.readv([(i,min(1024**2,end-i)) for i in range(offset,end,1024**2)]):
                    dest.write(block)
        assert partial.stat().st_size==receipt['bytes']
        partial.rename(target)
    assert target.stat().st_size==receipt['bytes']
    recovered = EVIDENCE/'recovered'
    recovered.mkdir(exist_ok=False)
    prefixes = tuple(f'{folder}/{TAG}/' for folder in ('reports','configs/experiments','evidence','scripts/reproduction','runs'))
    prefixes += (f'runs/{RUN_ID}/',)
    copied = 0
    with tarfile.open(target) as stream:
        for member in stream:
            assert member.isfile() and member.name.startswith(prefixes)
            assert (recovered/member.name).resolve().is_relative_to(recovered.resolve())
            stream.extract(member,recovered)
            dest = ROOT/member.name
            if not dest.exists():
                dest.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(recovered/member.name,dest)
                copied += 1
    previous.write(EVIDENCE/'delivery_receipt.json',dict(receipt,files_copied=copied,
                  recovery_seconds=time.perf_counter()-start,recovered=str(recovered)))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=('assets','deploy','cpu','launch','repair_launch','status','fetch'))
    action=parser.parse_args().action
    with connect() as client:
        globals()[action](client)
