"""Deploy and run additive round-two files in the isolated 5090 workspace."""
from __future__ import annotations

import argparse
import hashlib
import json
import posixpath
import shlex
import stat
from pathlib import Path

from sync_remote import _mkdirs, connect, run


ROOT = Path(__file__).resolve().parents[1]
REMOTE = "/home/hzeng/project/FAD_REFRESH_20261021"
PYTHON = "/home/hzeng/envs/FAD_env/bin/python"
FILES = [
    "scripts/reproduction/feature_round2_blocks_20261024.py",
    "scripts/reproduction/feature_round2_benchmark_20261024.py",
    "configs/experiments/feature_round2_20261024/frozen_plan.json",
    "configs/experiments/feature_round2_20261024/FROZEN.json",
    "configs/experiments/feature_round2_20261024/smoke_ids.json",
    "configs/experiments/feature_round2_20261024/smoke.json",
    "configs/experiments/feature_round2_20261024/development_random.json",
    "configs/experiments/feature_round2_20261024/development_motif.json",
]


def push(client, paths: list[str]) -> None:
    sftp = client.open_sftp()
    try:
        for relative in paths:
            local = ROOT / relative
            assert local.is_file() and local.resolve().is_relative_to(ROOT.resolve())
            remote = posixpath.join(REMOTE, relative.replace("\\", "/"))
            _mkdirs(sftp, posixpath.dirname(remote))
            try:
                with sftp.open(remote, "rb") as handle:
                    old = hashlib.sha256(handle.read()).digest()
            except OSError:
                old = None
            new = hashlib.sha256(local.read_bytes()).digest()
            if old is not None:
                assert old == new, f"Remote additive file differs: {relative}"
                print("already identical", relative)
                continue
            sftp.put(str(local), remote)
            print("pushed", relative)
    finally:
        sftp.close()


def pull(client, paths: list[str]) -> None:
    dest = ROOT / "evidence/feature_round2_20261024"
    sftp = client.open_sftp()
    def copy(remote: str, local: Path) -> None:
        local.mkdir(parents=True, exist_ok=True)
        for entry in sftp.listdir_attr(remote):
            child = remote + "/" + entry.filename
            if stat.S_ISDIR(entry.st_mode):
                copy(child, local / entry.filename)
            elif entry.filename.endswith((".csv", ".json", ".log")) or entry.filename in ("DONE", "FAILED"):
                sftp.get(child, str(local / entry.filename))
    try:
        for relative in paths:
            assert relative.startswith("runs/feature_round2_")
            copy(posixpath.join(REMOTE, relative), dest / relative)
            print("pulled", relative)
    finally:
        sftp.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["probe", "push", "launch", "status", "pull"])
    parser.add_argument("args", nargs="*")
    args = parser.parse_args()
    client = connect()
    try:
        if args.mode == "probe":
            script = "import json,os,psutil,pathlib,shutil; r=pathlib.Path('.'); m=psutil.virtual_memory(); print(json.dumps({'cpu':os.cpu_count(),'load':os.getloadavg(),'available_gb':round(m.available/2**30,2),'disk_free_gb':round(shutil.disk_usage(r).free/2**30,2),'required':{p:(r/p).exists() for p in ['scripts/run_experiment.py','scripts/reproduction/refresh_benchmark_20261021.py','scripts/reproduction/refresh_reference_benchmark_20261021.py','runs/refresh20261021_reference_features/metrics.csv','runs/refresh20261021_reference_features/reference_validation.json','data/features/refresh_20261021/nupack.csv']},'active_python':[(p.pid,p.name(),p.cmdline()[-3:]) for p in psutil.process_iter(['name','cmdline']) if p.info['name'] and 'python' in p.info['name'].lower() and any('run_experiment.py' in x or 'feature_round2' in x for x in (p.info['cmdline'] or []))]}))"
            print(run(client, "cd " + shlex.quote(REMOTE) + " && " + shlex.quote(PYTHON) +
                      " -c " + shlex.quote(script), timeout=30))
        elif args.mode == "push":
            push(client, args.args or FILES)
        elif args.mode == "launch":
            config, run_id = args.args
            assert config.startswith("configs/experiments/feature_round2_20261024/")
            assert run_id.startswith("feature_round2_")
            content = json.loads((ROOT / config).read_text(encoding="utf-8"))
            assert content["arguments"]["workers"] <= 7
            argv = ["nohup", "nice", "-n", "15", "env", "PYTHONUNBUFFERED=1", "OMP_NUM_THREADS=1",
                    "OPENBLAS_NUM_THREADS=1", "MKL_NUM_THREADS=1", PYTHON,
                    "scripts/run_experiment.py", config, "--run-id", run_id]
            code = ("import subprocess,pathlib,json;root=pathlib.Path(" + repr(REMOTE) + ");"
                    "(root/'runs').mkdir(exist_ok=True);"
                    "assert not (root/'runs'/" + repr(run_id) + ").exists();"
                    "log=open(root/'runs'/(" + repr(run_id) + "+'_launcher.log'),'x');"
                    "p=subprocess.Popen(" + repr(argv) + ",cwd=root,stdin=subprocess.DEVNULL,"
                    "stdout=log,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True);"
                    "print(json.dumps({'pid':p.pid,'run_id':" + repr(run_id) + "}))")
            print(run(client, "/usr/bin/python3 -c " + shlex.quote(code), timeout=20))
        elif args.mode == "status":
            code = ("import pathlib,json;root=pathlib.Path(" + repr(REMOTE) + ");out=[]\n"
                    "for p in sorted((root/'runs').glob('feature_round2_*')):\n"
                    " if not p.is_dir():continue\n"
                    " f=p/'metrics.csv';g=p/'checkpoints/progress.json';"
                    "out.append({'id':p.name,'marker':next((x for x in ['DONE','FAILED'] if (p/x).exists()),'RUNNING'),"
                    "'rows':sum(1 for _ in f.open())-1 if f.exists() else 0,"
                    "'progress':json.loads(g.read_text()) if g.exists() else None,"
                    "'tail':(p/'stdout.log').read_text()[-300:] if (p/'stdout.log').exists() else ''})\n"
                    "print(json.dumps(out,ensure_ascii=False))")
            print(run(client, "/usr/bin/python3 -c " + shlex.quote(code), timeout=20))
        elif args.mode == "pull":
            pull(client, args.args)
    finally:
        client.close()


if __name__ == "__main__":
    main()
