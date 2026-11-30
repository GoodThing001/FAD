"""Isolated RTX 5090 execution and recovery of the registered predictive replay."""
import argparse
import json
from pathlib import Path
import shlex
import tarfile
import time
from rna_vns_ils_remote_20261102 import connect, python, PYTHON

ROOT = Path(__file__).resolve().parents[1]
TAG = 'batch_information_gain_20261103'
REMOTE = '/home/hzeng/project/FAD_BATCH_INFORMATION_GAIN_20261103'
GPU = 'GPU-2e4908ce-34eb-30fe-81e0-225de72fe8f2'
EVIDENCE = ROOT/'evidence'/TAG


def write(path, value):
    with path.open('x', encoding='utf-8') as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)


def deploy(client):
    EVIDENCE.mkdir(exist_ok=True)
    protected = json.loads((ROOT/'reports'/TAG/'preserved_inputs/files.json').read_text())
    files = [ROOT/'scripts/run_experiment.py']+[ROOT/p for p in protected]
    files += [ROOT/p for p in ['data/active_dataset.json', 'data/registry.csv', 'data/latest_20261021/dataset.csv', 'data/latest_20261021/reference.json']]
    for directory in ['scripts/reproduction/'+TAG, 'configs/experiments/'+TAG, 'reports/'+TAG+'/preserved_inputs']:
        files += [p for p in (ROOT/directory).rglob('*') if p.is_file() and '__pycache__' not in p.parts]
    files += [ROOT/'reports'/TAG/'preparation.json']
    payload = EVIDENCE/'payload.tar.gz'
    with tarfile.open(payload, 'x:gz') as archive:
        for path in sorted(set(files)):
            archive.add(path, arcname=path.relative_to(ROOT).as_posix(), recursive=False)
    print(python(client, 'from pathlib import Path; p=Path('+repr(REMOTE)+'); assert not p.exists(); p.mkdir()'))
    with client.open_sftp() as sftp:
        sftp.put(str(payload), REMOTE+'/payload.tar.gz')
    source = """from pathlib import Path
import tarfile,json
r=Path(REMOTE)
with tarfile.open(r/'payload.tar.gz') as archive:
 for m in archive:
  assert m.isfile() and (r/m.name).resolve().is_relative_to(r)
  archive.extract(m,r)
print(json.dumps({'deployed':str(r)}))
"""
    result = json.loads(python(client, 'REMOTE='+repr(REMOTE)+'\n'+source))
    write(EVIDENCE/'deployment.json', result)
    print(json.dumps(result))


def cpu(client):
    source = """import os,subprocess,json,sys
from pathlib import Path
import psutil,shutil,importlib.metadata,hashlib
r=Path(REMOTE); os.chdir(r)
env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
p=subprocess.run([sys.executable,'-B','scripts/run_experiment.py','configs/experiments/'+TAG+'/cpu-tests.json','--run-id',TAG+'_CPU_remote'],env=env,capture_output=True,text=True)
assert p.returncode==0,p.stdout+p.stderr
spec=json.loads((r/'configs/experiments'/TAG/'scorer.json').read_text())['TabICL'];identity=Path('/home/hzeng/project/FAD_REFRESH_20261021')
assert {k:importlib.metadata.version(k) for k in spec['numeric_environment']}==spec['numeric_environment']
expected=json.loads((r/'configs/experiments'/TAG/'source_identity.json').read_text())['files']; expected[spec['weight_path']]=spec['weight_sha256']
assert all(hashlib.sha256((identity/k).read_bytes()).hexdigest()==v for k,v in expected.items())
receipt={'CPU_tests':json.loads((r/'reports'/TAG/'CPU_RULE_TESTS_PASS.json').read_text()),'packages':spec['numeric_environment'],
 'memory_available_GiB':psutil.virtual_memory().available/2**30,'disk_free_GiB':shutil.disk_usage(r).free/2**30,
 'GPU':subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,name,memory.total,memory.free,utilization.gpu','--format=csv,noheader']).decode(),'model_calls_added':0}
(r/'reports'/TAG/'resource_admission.json').write_text(json.dumps(receipt,indent=2))
print(json.dumps(receipt))
"""
    result = json.loads(python(client, 'REMOTE='+repr(REMOTE)+'\nTAG='+repr(TAG)+'\n'+source, 300))
    write(EVIDENCE/'remote_CPU_and_resources.json', result)
    print(json.dumps(result))


def launch(client):
    source = """import os,subprocess,json,time
from pathlib import Path
r=Path(REMOTE);task=r/'reports'/TAG
assert (task/'CPU_RULE_TESTS_PASS.json').is_file() and not (r/'runs'/TAG).exists() and not (task/'launch.json').exists()
env=dict(os.environ,CUDA_VISIBLE_DEVICES=GPU,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',PYTHONUNBUFFERED='1')
with (task/'console.log').open('xb') as log:
 p=subprocess.Popen(['nohup',PYTHON,'-B','scripts/reproduction/'+TAG+'/supervisor.py'],cwd=r,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
receipt={'pid':p.pid,'launched_unix':time.time(),'workspace':str(r),'GPU_uuid':GPU,'automatic_retry':False}
(task/'launch.json').write_text(json.dumps(receipt))
print(json.dumps(receipt))
"""
    prefix = '\n'.join(k+'='+repr(v) for k, v in {'REMOTE': REMOTE, 'TAG': TAG, 'GPU': GPU, 'PYTHON': PYTHON}.items())+'\n'
    result = json.loads(python(client, prefix+source))
    write(EVIDENCE/'launch.json', result)
    print(json.dumps(result))


def status(client):
    source = """from pathlib import Path
import json,time,psutil
r=Path(REMOTE);t=r/'reports'/TAG;out={'sample_unix':time.time()}
for name in ['started.json','progress.json','call_ledger.json','FAILED.json','replay_independent_audit.json','candidate_independent_audit.json','process_costs.json','development_decision.json','decision.json','execution_complete.json']:
 p=t/name
 if p.exists():out[name]=json.loads(p.read_text())
out['markers']={name:json.loads((r/'runs'/TAG/name).read_text()) for name in ['DONE','FAILED'] if (r/'runs'/TAG/name).exists()}
archive=r/'delivery.tar.gz'
if archive.exists():out['delivery_archive_bytes']=archive.stat().st_size
p=t/'console.log';out['console_tail']=p.read_text(errors='replace')[-2500:] if p.exists() else ''
if (t/'started.json').exists():
 pid=json.loads((t/'started.json').read_text())['pid']
 if psutil.pid_exists(pid):
  p=psutil.Process(pid);out['self_CPU_seconds']=sum(p.cpu_times()[:2]);out['RSS_GiB']=p.memory_info().rss/2**30
print(json.dumps(out))
"""
    print(python(client, 'REMOTE='+repr(REMOTE)+'\nTAG='+repr(TAG)+'\n'+source))


def transfer_status(client):
    with client.open_sftp() as sftp:
        metadata = sftp.stat(REMOTE+'/delivery.tar.gz')
        with sftp.open(REMOTE+'/delivery.tar.gz', 'rb') as stream:
            stream.settimeout(30)
            chunk = stream.read(32768)
    result = {'archive_bytes':metadata.st_size, 'probe_bytes_received':len(chunk), 'gzip_header':chunk[:2].hex(), 'model_calls_added':0}
    write(EVIDENCE/'transfer_probe.json', result)
    print(json.dumps(result))


def fetch(client):
    source = """from pathlib import Path
import tarfile,json,time
r=Path(REMOTE);assert (r/'reports'/TAG/'execution_complete.json').exists()
p=r/'delivery.tar.gz';assert not p.exists();files=[];cpu=time.process_time();wall=time.time()
with tarfile.open(p,'x:gz',compresslevel=1) as archive:
 for name in ['reports/'+TAG,'runs/'+TAG,'runs/'+TAG+'_CPU_remote','configs/experiments/'+TAG,'scripts/reproduction/'+TAG,'runs/'+TAG+'_candidates']:
  for file in (r/name).rglob('*'):
   if file.is_file() and '__pycache__' not in file.parts:
    archive.add(file,arcname=file.relative_to(r).as_posix(),recursive=False);files.append({'path':file.relative_to(r).as_posix(),'bytes':file.stat().st_size})
result={'archive':str(p),'archive_bytes':p.stat().st_size,'files':files,'packaging_CPU_seconds':time.process_time()-cpu,'packaging_wall_seconds':time.time()-wall}
print(json.dumps(result))
"""
    result = json.loads(python(client, 'REMOTE='+repr(REMOTE)+'\nTAG='+repr(TAG)+'\n'+source, 1800))
    write(EVIDENCE/'inventory.json', result)
    target = EVIDENCE/'delivery.tar.gz.part'
    start, cpu = time.time(), time.process_time()
    with client.open_sftp() as sftp, sftp.open(result['archive'], 'rb') as remote, target.open('xb') as output:
        for begin in range(0, result['archive_bytes'], 16*1024**2):
            end = min(result['archive_bytes'], begin+16*1024**2)
            chunks = [(i, min(1024**2, end-i)) for i in range(begin, end, 1024**2)]
            for part in remote.readv(chunks):
                output.write(part)
    assert target.stat().st_size == result['archive_bytes']
    complete = EVIDENCE/'delivery.tar.gz'
    target.rename(complete)
    recovered = EVIDENCE/'recovered'
    recovered.mkdir(exist_ok=False)
    with tarfile.open(complete) as archive:
        for m in archive:
            assert m.isfile() and (recovered/m.name).resolve().is_relative_to(recovered.resolve())
            archive.extract(m, recovered)
    assert all((recovered/f['path']).stat().st_size == f['bytes'] for f in result['files'])
    write(EVIDENCE/'recovery.json', {'files':len(result['files']), 'archive_bytes':result['archive_bytes'],'CPU_seconds':time.process_time()-cpu,'wall_seconds':time.time()-start,'model_calls_added':0})
    print(json.dumps({'recovered':str(recovered),'files':len(result['files']),'archive_bytes':result['archive_bytes']}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['deploy', 'cpu', 'launch', 'status', 'fetch', 'transfer_status'])
    args = parser.parse_args()
    client = connect()
    try:
        globals()[args.mode](client)
    finally:
        client.close()
