"""Deploy and recover the isolated fixed-label TabPFN representation and rank-target comparison."""

import argparse
from datetime import datetime
import json
from pathlib import Path
import shutil
import tarfile
import time

from rna_vns_ils_remote_20261102 import connect, python, PYTHON

ROOT = Path(__file__).resolve().parents[1]
TAG = 'spearman_pb_localrank_20261109_r1'
REMOTE = '/home/hzeng/project/FAD_SPEARMAN_PB_LOCALRANK_20261109_R1'
GPU = 'GPU-2e4908ce-34eb-30fe-81e0-225de72fe8f2'
EVIDENCE = ROOT / 'evidence' / TAG
CFG = ROOT / 'configs/experiments' / TAG
TASK_FOLDERS = ('reports', 'configs/experiments', 'runs', 'evidence', 'scripts/reproduction')


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def run(client, source, timeout=60):
    scope = {'REMOTE': REMOTE, 'TAG': TAG, 'PYTHON': PYTHON, 'GPU': GPU,
             'TASK_FOLDERS': TASK_FOLDERS}
    return python(client, '\n'.join(k + '=' + repr(v) for k, v in scope.items()) + '\n' + source, timeout)


def payload_paths():
    plan = json.loads((CFG / 'frozen_plan.json').read_text(encoding='utf-8'))
    allowed_inputs = {
        'D0': 'data/latest_20261021/dataset.csv',
        'N': 'data/experiments/real_label_gain_20261109/N.csv',
        'R': 'data/experiments/real_label_gain_20261109/R_identities.csv',
    }
    assert plan['task'] == TAG and plan['inputs'] == allowed_inputs
    assert plan['R_labels_read'] is False and plan['S_labels_read'] is False
    names = [
        'scripts/run_experiment.py', 'data/registry.csv', 'data/active_dataset.json',
        'data/latest_20261021/reference.json', *allowed_inputs.values(),
        'scripts/reproduction/spearman_relations_20261109_r1/__init__.py',
        'scripts/reproduction/spearman_relations_20261109_r1/protocol.py',
        'scripts/reproduction/spearman_relations_20261109_r1/worker.py',
        'scripts/reproduction/spearman_relations_20261109_r1/models.py',
        'scripts/reproduction/tabpfn35_native_recovery2_20261028/__init__.py',
        'scripts/reproduction/tabpfn35_native_recovery2_20261028/adapters.py',
        'scripts/reproduction/tabpfn35_native_recovery2_20261028/common.py',
        'scripts/reproduction/tabpfn35_native_recovery2_20261028/state_record.py',
        'scripts/reproduction/tabpfn35_record_validation_20261028/__init__.py',
        'scripts/reproduction/tabpfn35_record_validation_20261028/state_record.py',
        'scripts/reproduction/tabpfn35_native_recovery1_20261028/__init__.py',
        'scripts/reproduction/tabpfn35_native_recovery1_20261028/common.py',
        'scripts/reproduction/spearman_gain_20261109_r1/__init__.py',
        'scripts/reproduction/spearman_gain_20261109_r1/worker.py',
        'scripts/reproduction/spearman_gain_20261109_r1/protocol.py',
        'configs/experiments/spearman_gain_20261109_r1/protocol.json',
        'scripts/reproduction/real_label_gain_20261109/__init__.py',
        'scripts/reproduction/real_label_gain_20261109/common.py',
        'configs/experiments/real_label_gain_20261109/source_identity.json',
        'scripts/reproduction/tabicl_round10_20261025/__init__.py',
        'scripts/reproduction/tabicl_round10_20261025/common.py',
        'scripts/reproduction/tabicl_round10_20261025/model.py',
        'scripts/reproduction/rnafm_round9_20261025/__init__.py',
        'scripts/reproduction/rnafm_round9_20261025/common.py',
        'tools/spearman_pb_localrank_remote_20261109_r1.py',
    ]
    names += [p.relative_to(ROOT).as_posix()
              for p in (ROOT / 'scripts/reproduction' / TAG).glob('*.py')]
    names += [p.relative_to(ROOT).as_posix() for p in CFG.iterdir() if p.is_file()]
    names += [f'evidence/{TAG}/{name}'
              for name in ('input_admission.json', 'local_resources.json', 'remote_resources.json', 'local_cpu_acceptance.json')]
    names = sorted(set(names))
    assert all((ROOT / name).is_file() for name in names), 'PAYLOAD_FILE_MISSING'
    assert {name for name in names if name.startswith('data/')} == {
        *allowed_inputs.values(), 'data/registry.csv', 'data/active_dataset.json',
        'data/latest_20261021/reference.json',
    }
    return names


def deploy(client):
    names = payload_paths()
    run(client, 'from pathlib import Path\nassert not Path(REMOTE).exists(), "REMOTE_ALREADY_EXISTS"\nprint("NEW_WORKSPACE")')
    payload = EVIDENCE / 'payload.tar.gz'
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    with tarfile.open(payload, 'x:gz', compresslevel=1) as archive:
        for name in names:
            archive.add(ROOT / name, arcname=name, recursive=False)
    run(client, 'from pathlib import Path\nPath(REMOTE).mkdir(exist_ok=False)\nprint("WORKSPACE_CREATED")')
    with client.open_sftp() as sftp:
        sftp.put(str(payload), REMOTE + '/payload.tar.gz')
    result = json.loads(run(client, '''import tarfile,json
from pathlib import Path
r=Path(REMOTE)
with tarfile.open(r/'payload.tar.gz') as archive:
 members=archive.getmembers()
 for member in members:
  assert member.isfile() and (r/member.name).resolve().is_relative_to(r)
  archive.extract(member,r)
print(json.dumps({'workspace':REMOTE,'files':len(members),'R_truth_uploaded':False,'S_uploaded':False}))
''', 120))
    write(EVIDENCE / 'deployment.json', dict(result, payload_bytes=payload.stat().st_size))
    print(json.dumps(result, ensure_ascii=False))


def launch(client):
    result = json.loads(run(client, '''import os,subprocess,json,time,shutil
from pathlib import Path
import psutil
r=Path(REMOTE);out=r/'reports'/TAG
assert not (out/'launch.json').exists() and not (out/'execution_started.json').exists()
assert not (r/'runs'/TAG).exists()
plan=json.loads((r/'configs/experiments'/TAG/'frozen_plan.json').read_text())
assert time.time()<plan['deadline_unix'], 'ORIGINAL_DEADLINE_EXPIRED'
gpu=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,name,memory.total,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True)
active=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_gpu_memory','--format=csv,noheader,nounits'],text=True)
selected=next([p.strip() for p in line.split(',')] for line in gpu.splitlines() if GPU in line)
assert selected[0]=='1' and selected[1]==GPU and '5090' in selected[2], 'PINNED_GPU_IDENTITY'
assert float(selected[4])>=8192, 'INSUFFICIENT_GPU_HEADROOM'
current_pids={int(line.split(',')[1].strip()) for line in active.splitlines() if line.strip()}
assert len(current_pids)+1<=8, 'SHARED_GPU_WORKER_LIMIT'
available=psutil.virtual_memory().available
assert available>=8*2**30, 'INSUFFICIENT_HOST_MEMORY'
free_disk=shutil.disk_usage(r).free
assert free_disk>=5*2**30, 'INSUFFICIENT_DISK_SPACE'
out.mkdir(parents=True,exist_ok=True)
resource=dict(sample_unix=time.time(),GPU=GPU,nvidia_smi=gpu,other_GPU_processes=active,
 distinct_existing_GPU_PIDs=sorted(current_pids),admitted_total_GPU_workers=len(current_pids)+1,
 logical_cpus=os.cpu_count(),load=os.getloadavg(),free_RAM_bytes=available,free_disk_bytes=free_disk,
 model_workers=1,BLAS_threads=1,allocator_cap_GiB=25,GPU_process_cap_GiB=28,tree_RSS_cap_GiB=24)
(out/'resource_admission.json').write_text(json.dumps(resource,indent=2))
env=dict(os.environ,CUDA_VISIBLE_DEVICES=GPU,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
 MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',PYTHONUNBUFFERED='1')
args=['nohup',PYTHON,'-X','utf8','-B','scripts/run_experiment.py',
 'configs/experiments/'+TAG+'/execute.json','--run-id',TAG]
with (out/'console.log').open('xb') as stream:
 process=subprocess.Popen(args,cwd=r,env=env,stdout=stream,stderr=subprocess.STDOUT,
  stdin=subprocess.DEVNULL,start_new_session=True)
receipt={'pid':process.pid,'launch_unix':time.time(),'workspace':REMOTE,'GPU':GPU,'command':args,
 'frozen_started_unix':plan['started_unix'],'frozen_deadline_unix':plan['deadline_unix']}
(out/'launch.json').write_text(json.dumps(receipt,indent=2))
print(json.dumps(receipt))
'''))
    write(EVIDENCE / 'launch.json', result)
    print(json.dumps(result, ensure_ascii=False))


def status(client):
    result = json.loads(run(client, '''from pathlib import Path
import json,time,psutil
r=Path(REMOTE);out=r/'reports'/TAG
result={'sample_unix':time.time(),'workspace':REMOTE}
names=['launch','resource_admission','progress','active_process','call_ledger','controller_budget',
 'budget_admission','process_costs','preflight_complete','development_decision',
 'independent_development_audit','execution_complete','failure','report_failure']
for name in names:
 p=out/(name+'.json')
 if p.is_file():result[name]=json.loads(p.read_text())
result['markers']=[name for name in ('DONE','FAILED','NOT_COMPLETE') if (r/'runs'/TAG/name).is_file()]
result['report_markers']=[name for name in ('DONE','FAILED','NOT_COMPLETE') if (out/name).is_file()]
result['processes']=[]
if 'launch' in result:
 try:
  proc=psutil.Process(result['launch']['pid'])
  if TAG in ' '.join(proc.cmdline()):
   for child in [proc,*proc.children(recursive=True)]:
    result['processes'].append({'pid':child.pid,'status':child.status(),'name':child.name(),
     'RSS_bytes':child.memory_info().rss})
 except (psutil.NoSuchProcess,psutil.AccessDenied):pass
def tail(path,n):
 with path.open('rb') as stream:
  stream.seek(max(0,path.stat().st_size-n));return stream.read().decode('utf-8','replace')
result['console_tail']=tail(out/'console.log',2000) if (out/'console.log').is_file() else ''
logs=sorted((out/'logs').glob('*.log'),key=lambda p:p.stat().st_mtime,reverse=True)[:3]
result['log_tails']={p.name:tail(p,1800) for p in logs}
print(json.dumps(result))
'''))
    write(EVIDENCE / 'latest_status.json', result)
    stamp = datetime.fromtimestamp(result['sample_unix']).strftime('%Y%m%d_%H%M%S')
    write(EVIDENCE / 'status' / f'{stamp}.json', result)
    print(json.dumps(result, ensure_ascii=False))


def fetch(client):
    result = json.loads(run(client, '''from pathlib import Path
import json,tarfile
r=Path(REMOTE);out=r/'reports'/TAG
markers=[name for name in ('DONE','FAILED') if (r/'runs'/TAG/name).is_file()]
assert markers, 'RUN_NOT_TERMINAL'
archive=r/'delivery.tar.gz'
if not archive.is_file():
 with tarfile.open(archive,'x:gz',compresslevel=1) as stream:
  for folder in TASK_FOLDERS:
   for path in (r/folder/TAG).rglob('*'):
    if path.is_file() and '__pycache__' not in path.parts:
     stream.add(path,arcname=path.relative_to(r).as_posix(),recursive=False)
print(json.dumps({'archive':str(archive),'bytes':archive.stat().st_size,'run_markers':markers}))
''', 300))
    target = EVIDENCE / 'delivery.tar.gz'
    partial = target.with_suffix(target.suffix + '.part')
    started = time.perf_counter()
    if not target.exists():
        assert not partial.exists(), 'PARTIAL_TRANSFER_PRESERVED_NO_AUTOMATIC_RETRY'
        with client.open_sftp() as sftp, sftp.open(result['archive'], 'rb') as source, partial.open('xb') as dest:
            for offset in range(0, result['bytes'], 16 * 1024**2):
                end = min(result['bytes'], offset + 16 * 1024**2)
                pieces = [(i, min(1024**2, end-i)) for i in range(offset, end, 1024**2)]
                for block in source.readv(pieces):
                    dest.write(block)
        assert partial.stat().st_size == result['bytes'], 'ARCHIVE_TRANSFER_SIZE'
        partial.replace(target)
    assert target.stat().st_size == result['bytes'], 'EXISTING_ARCHIVE_SIZE'
    recovered = EVIDENCE / 'recovered'
    recovered.mkdir(exist_ok=False)
    prefixes = [f'{folder}/{TAG}/' for folder in TASK_FOLDERS]
    with tarfile.open(target) as archive:
        for member in archive:
            assert member.isfile() and any(member.name.startswith(prefix) for prefix in prefixes)
            assert (recovered / member.name).resolve().is_relative_to(recovered.resolve())
            archive.extract(member, recovered)
    copied, identical, preserved = 0, 0, []
    for source in recovered.rglob('*'):
        if not source.is_file():
            continue
        relative = source.relative_to(recovered)
        dest = ROOT / relative
        if dest.exists():
            if dest.read_bytes() == source.read_bytes():
                identical += 1
            else:
                preserved.append(relative.as_posix())
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, dest)
        copied += 1
    configuration_conflicts = [name for name in preserved if name.startswith(f'configs/experiments/{TAG}/')]
    receipt = dict(result, files_copied=copied, identical_existing_files=identical,
                   different_existing_files_preserved=preserved,
                   configuration_conflicts=configuration_conflicts,
                   recovered_path=str(recovered), wall_seconds=time.perf_counter()-started,
                   R_truth_included=False, S_included=False,
                   status='CONFIGURATION_CONFLICT' if configuration_conflicts else 'RECOVERED')
    write(EVIDENCE / 'delivery_receipt.json', receipt)
    print(json.dumps(receipt, ensure_ascii=False))
    assert not configuration_conflicts, 'CONFIGURATION_DIFFERENCE_PRESERVED_FOR_REVIEW'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('deploy', 'launch', 'status', 'fetch'))
    action = parser.parse_args().action
    client = connect()
    try:
        globals()[action](client)
    finally:
        client.close()


if __name__ == '__main__':
    main()
