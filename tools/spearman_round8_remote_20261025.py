"""Transfer and launch isolated eighth-round runs on the 5090 server."""
from __future__ import annotations

import argparse
import json
import posixpath
import shlex
import stat
from pathlib import Path

from sync_remote import _mkdirs, connect, run


ROOT = Path(__file__).resolve().parents[1]
REMOTE = "/home/hzeng/project/FAD_REFRESH_20261021"
PYTHON = "/home/hzeng/envs/FAD_env/bin/python"
PREFIX = "configs/experiments/spearman_round8_20261024/"
FILES = [
    "scripts/reproduction/spearman_round8_models_20261025.py",
    "scripts/reproduction/spearman_round8_experiment_20261025.py",
] + [PREFIX + name for name in (
    "frozen_plan.json", "execution_rules.json", "smoke.json",
    "development_random.json", "development_motif.json")]


def push(client, files: list[str]) -> None:
    sftp = client.open_sftp()
    try:
        for relative in files:
            local = ROOT / relative
            if not local.is_file():
                raise FileNotFoundError(local)
            remote = posixpath.join(REMOTE, relative)
            _mkdirs(sftp, posixpath.dirname(remote))
            try:
                with sftp.open(remote, "rb") as handle:
                    existing = handle.read()
            except OSError:
                existing = None
            content = local.read_bytes()
            if existing is not None:
                if existing != content:
                    raise ValueError(f"existing remote file differs: {relative}")
                continue
            sftp.put(str(local), remote)
            print("pushed", relative)
    finally:
        sftp.close()


def pull(client, run_ids: list[str]) -> None:
    sftp = client.open_sftp()
    destination = ROOT / "evidence/spearman_round8_20261024/runs"

    def copy(remote: str, local: Path) -> None:
        local.mkdir(parents=True, exist_ok=True)
        for entry in sftp.listdir_attr(remote):
            child = remote + "/" + entry.filename
            if stat.S_ISDIR(entry.st_mode):
                copy(child, local / entry.filename)
            elif entry.filename.endswith((".csv", ".json", ".log")) or entry.filename in ("DONE", "FAILED"):
                sftp.get(child, str(local / entry.filename))

    try:
        for run_id in run_ids:
            if not run_id.startswith("spearman_round8_"):
                raise ValueError(run_id)
            copy(posixpath.join(REMOTE, "runs", run_id), destination / run_id)
            print("pulled", run_id)
    finally:
        sftp.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("probe", "push", "launch", "status", "pull"))
    parser.add_argument("args", nargs="*")
    args = parser.parse_args()
    client = connect()
    try:
        if args.mode == "probe":
            code = ("import json,os,psutil; m=psutil.virtual_memory();"
                    "print(json.dumps({'cpu':os.cpu_count(),'load':os.getloadavg(),"
                    "'available_gb':round(m.available/2**30,2),"
                    "'active_training':[(p.pid,' '.join(p.info.get('cmdline') or [])[:180]) "
                    "for p in psutil.process_iter(['cmdline']) if any('run_experiment.py' in x "
                    "or 'spearman_round8' in x for x in (p.info.get('cmdline') or []))]}))")
            print(run(client, "cd " + shlex.quote(REMOTE) + " && " + PYTHON +
                      " -c " + shlex.quote(code), timeout=30))
        elif args.mode == "push":
            push(client, args.args or FILES)
        elif args.mode == "launch":
            config, run_id = args.args
            if not config.startswith(PREFIX) or not run_id.startswith("spearman_round8_"):
                raise ValueError("round8 namespace required")
            content = json.loads((ROOT / config).read_text(encoding="utf-8"))
            if content["arguments"].get("workers", 1) > 7:
                raise ValueError("worker budget exceeded")
            argv = ["nohup", "nice", "-n", "15", "env", "PYTHONUNBUFFERED=1",
                    "OMP_NUM_THREADS=1", "OPENBLAS_NUM_THREADS=1", "MKL_NUM_THREADS=1",
                    PYTHON, "scripts/run_experiment.py", config, "--run-id", run_id]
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
                    "for p in sorted((root/'runs').glob('spearman_round8_*')):\n"
                    " if not p.is_dir():continue\n"
                    " f=p/'metrics.csv';g=p/'checkpoints/progress.json';"
                    "out.append({'id':p.name,'marker':next((x for x in ['DONE','FAILED'] "
                    "if (p/x).exists()),'RUNNING'),"
                    "'rows':sum(1 for _ in f.open())-1 if f.exists() else 0,"
                    "'cell_checkpoints':len(list((p/'checkpoints/cells').glob('*.json'))) "
                    "if (p/'checkpoints/cells').exists() else 0,"
                    "'progress':json.loads(g.read_text()) if g.exists() else None,"
                    "'tail':(p/'stdout.log').read_text()[-400:] if (p/'stdout.log').exists() else ''})\n"
                    "print(json.dumps(out,ensure_ascii=False))")
            print(run(client, "/usr/bin/python3 -c " + shlex.quote(code), timeout=20))
        elif args.mode == "pull":
            pull(client, args.args)
    finally:
        client.close()


if __name__ == "__main__":
    main()
