"""Additive 5090 GPU1 neural-reference experiment deployment and launch."""
from __future__ import annotations

import argparse
import hashlib
import json
import posixpath
import shlex
from pathlib import Path

from sync_remote import _mkdirs, connect, run

ROOT = Path(__file__).resolve().parents[1]
REMOTE = '/home/hzeng/project/FAD_REFRESH_20261021'
PYTHON = '/home/hzeng/envs/FAD_env/bin/python'
FILES = [
    'scripts/reproduction/refresh_gpu_reference_20261021.py',
    'scripts/reproduction/refresh_gpu_reference_recovery_20261021.py',
    'configs/experiments/refresh_gpu_reference_20261021/smoke.json',
    'configs/experiments/refresh_gpu_reference_20261021/development.json',
    'configs/experiments/refresh_gpu_reference_20261021/recovery.json',
]
RUNS = {
    'smoke': 'refresh20261021_gpu_reference_smoke',
    'development': 'refresh20261021_gpu_reference_development',
    'recovery': 'refresh20261021_gpu_reference_recovery1',
}


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def deploy(client):
    sftp = client.open_sftp()
    try:
        for rel in FILES:
            local = ROOT / rel
            remote = posixpath.join(REMOTE, rel)
            content = local.read_bytes()
            try:
                with sftp.open(remote, 'rb') as f:
                    existing = f.read()
                if existing != content:
                    raise RuntimeError(f'Refusing to overwrite different remote file: {rel}')
                print('unchanged', rel, sha(content))
                continue
            except FileNotFoundError:
                pass
            _mkdirs(sftp, posixpath.dirname(remote))
            sftp.put(str(local), remote)
            with sftp.open(remote, 'rb') as f:
                assert sha(f.read()) == sha(content)
            print('uploaded', rel, sha(content))
    finally:
        sftp.close()


def launch(client, phase):
    rid = RUNS[phase]
    config = f'configs/experiments/refresh_gpu_reference_20261021/{phase}.json'
    args = [
        'nohup', 'nice', '-n', '15', 'env', 'PYTHONUNBUFFERED=1',
        'OMP_NUM_THREADS=1', 'OPENBLAS_NUM_THREADS=1', 'MKL_NUM_THREADS=1',
        'CUDA_VISIBLE_DEVICES=1', 'CUBLAS_WORKSPACE_CONFIG=:4096:8',
        PYTHON, 'scripts/run_experiment.py', config, '--run-id', rid,
    ]
    code = (
        f"import subprocess,pathlib,json;root=pathlib.Path({REMOTE!r});"
        f"assert not (root/'runs'/{rid!r}).exists();"
        f"assert not (root/'runs'/({rid!r}+'_launcher.log')).exists();"
        f"assert (root/'runs/refresh20261021_reference_features/DONE').exists();"
        f"log=open(root/'runs'/({rid!r}+'_launcher.log'),'x');"
        f"p=subprocess.Popen({args!r},cwd=root,stdin=subprocess.DEVNULL,"
        f"stdout=log,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True);"
        f"print(json.dumps({{'pid':p.pid,'run_id':{rid!r}}}))"
    )
    print(run(client, '/usr/bin/python3 -c ' + shlex.quote(code), timeout=20))


def status(client):
    code = (
        f"import pathlib,json;root=pathlib.Path({REMOTE!r});out=[]\n"
        f"for rid in {list(RUNS.values())!r}:\n"
        f" p=root/'runs'/rid;f=p/'metrics.csv';q=p/'checkpoints/progress.json';"
        f"out.append({{'run_id':rid,'exists':p.exists(),"
        f"'marker':next((x for x in ['DONE','FAILED'] if (p/x).exists()),'RUNNING') if p.exists() else 'ABSENT',"
        f"'rows':sum(1 for _ in f.open())-1 if f.exists() else 0,"
        f"'progress':json.loads(q.read_text()) if q.exists() else None,"
        f"'tail':(p/'stdout.log').read_text(errors='replace')[-500:] if (p/'stdout.log').exists() else ''}})\n"
        f"print(json.dumps(out,indent=2))"
    )
    print(run(client, '/usr/bin/python3 -c ' + shlex.quote(code), timeout=20))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['deploy', 'smoke', 'development', 'recovery', 'status'])
    a = p.parse_args()
    client = connect()
    try:
        if a.mode == 'deploy':
            deploy(client)
        elif a.mode == 'status':
            status(client)
        else:
            launch(client, a.mode)
    finally:
        client.close()


if __name__ == '__main__':
    main()
