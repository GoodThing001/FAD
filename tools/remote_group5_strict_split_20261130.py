"""Launch once, observe, or recover the strict split experiment."""
import argparse
import json
from pathlib import Path
import shlex
import tarfile

from group5_final_remote_20261129 import ROOT, REMOTE
from sync_remote import connect, _mkdirs

TAG = "group5_strict_split_20261130"
CONFIG = f"configs/experiments/{TAG}/execute.json"
ENTRYPOINT = f"tools/run_{TAG}.py"
PYTHON = "/home/hzeng/envs/tabpfn35_native_20261028/bin/python"


def remote(client, source):
    prefix = f"ROOT={REMOTE!r}\nTAG={TAG!r}\nCONFIG={CONFIG!r}\nPYTHON={PYTHON!r}\n"
    _, stdout, stderr = client.exec_command("python3 -B -c " + shlex.quote(prefix + source), timeout=90)
    result, error = stdout.read().decode(), stderr.read().decode()
    if stdout.channel.recv_exit_status():
        raise RuntimeError(error or result)
    return json.loads(result)


def launch(client):
    with client.open_sftp() as sftp:
        for filename in (CONFIG, ENTRYPOINT):
            target = f"{REMOTE}/{filename}"
            _mkdirs(sftp, target.rsplit("/", 1)[0])
            with sftp.open(target, "wx") as handle:
                handle.write((ROOT / filename).read_bytes())
    return remote(client, """
import json, os, shutil, subprocess, time
from pathlib import Path
root = Path(ROOT)
out = root / 'reports' / TAG
assert not (root / 'runs' / TAG).exists()
assert (root / 'reports/group5_final_20261129/shared_splits.json').is_file()
assert shutil.disk_usage(root).free > 2 * 2**30
gpus = subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.free,utilization.gpu',
                               '--format=csv,noheader,nounits'],text=True)
rows = [line.split(', ') for line in gpus.strip().splitlines()]
available = [row for row in rows if int(row[1]) >= 8192 and int(row[2]) < 25]
assert available, 'No eligible GPU'
gpu = min(available, key=lambda row: (int(row[2]), -int(row[1])))[0]
out.mkdir(exist_ok=False)
env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
           MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1', PYTHONUNBUFFERED='1')
command = ['nohup', PYTHON, '-B', 'scripts/run_experiment.py', CONFIG, '--run-id', TAG]
with (out/'console.log').open('xb') as output:
    job = subprocess.Popen(command,cwd=root,env=env,stdout=output,stderr=subprocess.STDOUT,
                           stdin=subprocess.DEVNULL,start_new_session=True)
receipt = dict(pid=job.pid, workspace=ROOT, GPU=gpu, resources=gpus, timestamp=time.time(), command=command)
(out/'launch.json').write_text(json.dumps(receipt))
print(json.dumps(receipt))
""")


def status(client):
    return remote(client, """
import json
from pathlib import Path
root = Path(ROOT)
out = root / 'reports' / TAG
run = root / 'runs' / TAG
result = {}
for key in ('launch', 'progress', 'execution_complete'):
    path = out / (key + '.json')
    if path.is_file():
        try:
            result[key] = json.loads(path.read_text())
        except json.JSONDecodeError:
            pass
result['markers'] = [key for key in ('DONE', 'FAILED') if (run/key).is_file()]
log = out/'console.log'
if log.is_file():
    result['stdout_tail'] = log.read_text(errors='replace')[-900:]
print(json.dumps(result))
""")


def fetch(client):
    receipt = remote(client, """
import json,tarfile
from pathlib import Path
root = Path(ROOT)
out = root / 'reports' / TAG
assert (root/'runs'/TAG/'DONE').is_file()
assert (out/'execution_complete.json').is_file()
archive = out.parent / (TAG + '_delivery.tar.gz')
if not archive.exists():
    temporary = archive.with_suffix('.part')
    with tarfile.open(temporary, 'w:gz', compresslevel=1) as tar:
        for path in [out, root/'runs'/TAG]:
            tar.add(path, arcname=str(path.relative_to(root)))
    temporary.rename(archive)
print(json.dumps(dict(path=str(archive), bytes=archive.stat().st_size)))
""")
    folder = ROOT / "evidence" / TAG
    folder.mkdir(parents=True, exist_ok=True)
    archive = folder / "delivery.tar.gz"
    if not archive.exists():
        temporary = archive.with_suffix(".part")
        with client.open_sftp() as sftp:
            sftp.get(receipt["path"], str(temporary))
        assert temporary.stat().st_size == receipt["bytes"]
        temporary.rename(archive)
    assert archive.stat().st_size == receipt["bytes"]
    with tarfile.open(archive) as tar:
        for member in tar:
            target = ROOT / member.name
            assert target.resolve().is_relative_to(ROOT)
            if member.isfile():
                payload = tar.extractfile(member).read()
                if target.exists():
                    assert target.read_bytes() == payload, target
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(payload)
    return receipt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("launch", "status", "fetch"))
    args = parser.parse_args()
    client = connect()
    try:
        print(json.dumps(globals()[args.action](client), ensure_ascii=False))
    finally:
        client.close()


if __name__ == "__main__":
    main()
