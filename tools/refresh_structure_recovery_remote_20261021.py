"""Additively deploy and launch the independently checked structure recovery."""
from __future__ import annotations

import argparse
import hashlib
import posixpath
import shlex
from pathlib import Path

from sync_remote import _mkdirs, connect, run
from refresh_remote_20261021 import REMOTE, PY


ROOT=Path(__file__).resolve().parents[1]
FILES=[
    'scripts/reproduction/refresh_structure_recovery_20261021.py',
    'configs/experiments/refresh_20261021/structure_recovery1.json',
]
RID='refresh20261021_structure_recovery1'


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def deploy(client) -> None:
    sftp=client.open_sftp()
    try:
        for rel in FILES:
            local=ROOT/rel
            remote=posixpath.join(REMOTE,rel)
            content=local.read_bytes()
            try:
                with sftp.open(remote,'rb') as stream:
                    assert stream.read()==content,f'Refusing overwrite: {rel}'
                print('unchanged',rel,digest(content))
                continue
            except FileNotFoundError:
                pass
            _mkdirs(sftp,posixpath.dirname(remote))
            sftp.put(str(local),remote)
            with sftp.open(remote,'rb') as stream:
                assert digest(stream.read())==digest(content)
            print('uploaded',rel,digest(content))
    finally:
        sftp.close()


def launch(client) -> None:
    argv=['nohup','nice','-n','15','env','PYTHONUNBUFFERED=1',
          'OMP_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1','MKL_NUM_THREADS=1',
          PY,'scripts/run_experiment.py',
          'configs/experiments/refresh_20261021/structure_recovery1.json',
          '--run-id',RID]
    code=(
        f"import pathlib,subprocess,json,psutil;root=pathlib.Path({REMOTE!r});"
        f"old='refresh20261021_structure';"
        f"assert (root/'runs'/old/'metrics.csv').exists();"
        f"assert not (root/'runs'/old/'DONE').exists();"
        f"assert (root/'reports/ORCHESTRATOR_FAILED.json').exists();"
        f"assert not any(any(a.endswith('/refresh_benchmark_20261021.py') "
        f"for a in (p.info['cmdline'] or [])) and old in ' '.join(p.info['cmdline'] or []) "
        f"for p in psutil.process_iter(['cmdline']));"
        f"assert not (root/'runs'/{RID!r}).exists();"
        f"assert not (root/'runs'/({RID!r}+'_launcher.log')).exists();"
        f"log=open(root/'runs'/({RID!r}+'_launcher.log'),'x');"
        f"p=subprocess.Popen({argv!r},cwd=root,stdin=subprocess.DEVNULL,"
        f"stdout=log,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True);"
        f"print(json.dumps({{'pid':p.pid,'run_id':{RID!r}}}))"
    )
    print(run(client,'/usr/bin/python3 -c '+shlex.quote(code),timeout=20))


def main() -> None:
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['deploy','launch'])
    args=parser.parse_args()
    client=connect()
    try:
        if args.mode=='deploy':
            deploy(client)
        else:
            launch(client)
    finally:
        client.close()


if __name__=='__main__':
    main()
