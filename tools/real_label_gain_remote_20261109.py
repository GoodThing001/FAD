"""Run the approved fixed-context comparison on one isolated RTX5090 process."""
import argparse
import json
from pathlib import Path
import shutil
import tarfile
import time

from rna_vns_ils_remote_20261102 import connect, python, PYTHON

ROOT = Path(__file__).resolve().parents[1]
TAG = 'real_label_gain_20261109'
REMOTE = '/home/hzeng/project/FAD_REAL_LABEL_GAIN_20261109'
GPU = 'GPU-2e4908ce-34eb-30fe-81e0-225de72fe8f2'
EVIDENCE = ROOT / 'evidence' / TAG


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def run(client, source, timeout=60):
    prefix = '\n'.join(k + '=' + repr(v) for k, v in {'REMOTE': REMOTE, 'TAG': TAG, 'PYTHON': PYTHON, 'GPU': GPU}.items())
    return python(client, prefix + '\n' + source, timeout)


def deploy(client):
    files = [ROOT / 'scripts/run_experiment.py']
    files += [ROOT / p for p in ('data/active_dataset.json', 'data/registry.csv', 'data/latest_20261021/dataset.csv', 'data/latest_20261021/reference.json')]
    files += [ROOT / 'scripts/reproduction' / TAG / name for name in
              ('__init__.py', 'common.py', 'model.py', 'entrypoint.py', 'supervisor.py', 'cpu_tests.py')]
    for folder in ('configs/experiments/' + TAG, 'data/experiments/' + TAG):
        files += [p for p in (ROOT / folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts]
    files.append(ROOT / 'reports' / TAG / 'preparation.json')
    assert all('sealed_R' not in p.parts and 'restricted_source' not in p.parts for p in files)
    payload = EVIDENCE / 'payload.tar.gz'
    with tarfile.open(payload, 'x:gz') as archive:
        for p in sorted(set(files)):
            archive.add(p, arcname=p.relative_to(ROOT).as_posix(), recursive=False)
        archive.add('C:/Users/mmc/.agents/skills/get-available-resources/scripts/detect_resources.py', arcname='tools/detect_resources.py')
    print(run(client, 'from pathlib import Path\np=Path(REMOTE)\nassert not p.exists()\np.mkdir()\nprint("WORKSPACE_CREATED")'))
    with client.open_sftp() as sftp:
        sftp.put(str(payload), REMOTE + '/payload.tar.gz')
    result = run(client, """from pathlib import Path
import tarfile,json
r=Path(REMOTE)
with tarfile.open(r/'payload.tar.gz') as archive:
 for m in archive:
  assert m.isfile() and (r/m.name).resolve().is_relative_to(r)
  archive.extract(m,r)
print(json.dumps({'workspace':str(r),'R_labels_uploaded':False}))
""")
    write(EVIDENCE / 'deployment.json', json.loads(result))
    write(EVIDENCE / 'payload_files.json', [p.relative_to(ROOT).as_posix() for p in sorted(set(files))])
    print(result)


def cpu(client):
    result = run(client, """from pathlib import Path
import os,subprocess,json,importlib.metadata
r=Path(REMOTE);os.chdir(r)
env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
p=subprocess.run([PYTHON,'-B','scripts/run_experiment.py','configs/experiments/'+TAG+'/cpu-tests.json','--run-id',TAG+'_CPU_remote'],env=env,capture_output=True,text=True)
assert p.returncode==0,p.stdout+p.stderr
q=subprocess.run([PYTHON,'-B','tools/detect_resources.py','--output','reports/'+TAG+'/resources.json'],env=env,capture_output=True,text=True)
assert q.returncode==0,q.stderr
spec=json.loads((r/'configs/experiments'/TAG/'scorer.json').read_text())['TabICL']
packages={k:importlib.metadata.version(k) for k in spec['numeric_environment']}
assert packages==spec['numeric_environment']
result={'CPU_tests':json.loads((r/'reports'/TAG/'CPU_RULE_TESTS_PASS.json').read_text()),'packages':packages,'GPU':subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,name,memory.total,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True),'model_calls_added':0}
(r/'reports'/TAG/'resource_admission.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result))
""", 300)
    write(EVIDENCE / 'remote_CPU_and_resources.json', json.loads(result))
    print(result)


def launch(client):
    result = run(client, """from pathlib import Path
import os,subprocess,json,time
r=Path(REMOTE);out=r/'reports'/TAG
assert (out/'CPU_RULE_TESTS_PASS.json').is_file() and not (out/'launch.json').exists() and not (r/'runs'/TAG).exists()
env=dict(os.environ,CUDA_VISIBLE_DEVICES=GPU,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',PYTHONUNBUFFERED='1')
with (out/'console.log').open('xb') as log:
 p=subprocess.Popen(['nohup',PYTHON,'-B','scripts/reproduction/'+TAG+'/supervisor.py'],cwd=r,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
receipt={'pid':p.pid,'launched_unix':time.time(),'GPU_uuid':GPU,'workspace':str(r),'automatic_retry':False}
(out/'launch.json').write_text(json.dumps(receipt,indent=2))
print(json.dumps(receipt))
""")
    write(EVIDENCE / 'launch.json', json.loads(result))
    print(result)


def status(client):
    print(run(client, """from pathlib import Path
import json,time
r=Path(REMOTE);out=r/'reports'/TAG;result={'sample_unix':time.time()}
for name in ['progress.json','call_ledger.json','FAILED.json','process_costs.json','execution_complete.json','prediction_runtime.json','prediction_weight_no_update.json']:
 p=out/name
 if p.exists():result[name]=json.loads(p.read_text())
result['markers']=[name for name in ['DONE','FAILED'] if (r/'runs'/TAG/name).exists()]
p=out/'console.log';result['console_tail']=p.read_text(errors='replace')[-2000:] if p.exists() else ''
print(json.dumps(result))
"""))


def fetch(client):
    result = json.loads(run(client, """from pathlib import Path
import json,tarfile
r=Path(REMOTE);out=r/'reports'/TAG
assert (out/'execution_complete.json').exists()
path=r/'delivery.tar.gz'
assert not path.exists()
with tarfile.open(path,'x:gz',compresslevel=1) as archive:
 for directory in ['reports/'+TAG,'runs/'+TAG,'runs/'+TAG+'_CPU_remote']:
  for p in (r/directory).rglob('*'):
   if p.is_file() and '__pycache__' not in p.parts:archive.add(p,arcname=p.relative_to(r).as_posix(),recursive=False)
print(json.dumps({'archive':str(path),'bytes':path.stat().st_size}))
""", 300))
    target = EVIDENCE / 'delivery.tar.gz'
    start = time.time()
    with client.open_sftp() as sftp, sftp.open(result['archive'], 'rb') as remote, target.open('xb') as stream:
        for begin in range(0, result['bytes'], 16 * 1024**2):
            end = min(result['bytes'], begin + 16 * 1024**2)
            for part in remote.readv([(i, min(1024**2, end - i)) for i in range(begin, end, 1024**2)]):
                stream.write(part)
    assert target.stat().st_size == result['bytes']
    recovered = EVIDENCE / 'recovered'
    recovered.mkdir(exist_ok=False)
    with tarfile.open(target) as archive:
        for m in archive:
            assert m.isfile() and (recovered / m.name).resolve().is_relative_to(recovered.resolve())
            archive.extract(m, recovered)
    copied = 0
    for p in recovered.rglob('*'):
        if not p.is_file():
            continue
        dest = ROOT / p.relative_to(recovered)
        if dest.exists():
            if dest.read_bytes() == p.read_bytes():
                continue
            if dest.name == 'CPU_RULE_TESTS_PASS.json':
                dest = dest.with_name('CPU_RULE_TESTS_PASS_remote.json')
            else:
                raise ValueError('Local delivery destination differs: ' + str(dest))
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, dest)
        copied += 1
    write(EVIDENCE / 'delivery_receipt.json', dict(result, copied_files=copied, recovery_wall_seconds=time.time() - start, R_labels_uploaded=False))
    print(json.dumps({'copied_files': copied, 'archive_bytes': result['bytes']}))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('command', choices=['deploy', 'cpu', 'launch', 'status', 'fetch'])
    args = p.parse_args()
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    client = connect()
    try:
        globals()[args.command](client)
    finally:
        client.close()


if __name__ == '__main__':
    main()
