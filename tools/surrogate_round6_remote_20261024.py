"""Launch and retrieve isolated sixth-round jobs on 5090."""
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
PREFIX = "configs/experiments/surrogate_round6_20261024/"
FILES = ["scripts/reproduction/surrogate_round6_replay_20261024.py",
         "scripts/reproduction/surrogate_round6_replay_20261024_v2.py"] + [
    PREFIX + name for name in ("frozen_plan.json", "smoke_learning.json",
                               "smoke_replay.json", "development_learning.json",
                               "development_replay.json", "confirmation_greedy.json",
                               "confirmation_greedy_diverse.json", "smoke_replay_v2.json",
                               "development_replay_v2.json", "confirmation_greedy_v2.json",
                               "confirmation_greedy_diverse_v2.json")]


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
                    old = handle.read()
            except OSError:
                old = None
            new = local.read_bytes()
            if old is not None:
                assert old == new, f"Remote frozen file differs: {relative}"
                continue
            sftp.put(str(local), remote)
            print("pushed", relative)
    finally:
        sftp.close()


def pull(client, run_ids: list[str]) -> None:
    sftp = client.open_sftp()
    destination = ROOT / "evidence/surrogate_round6_20261024/runs"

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
            assert run_id.startswith("surrogate_round6_")
            copy(posixpath.join(REMOTE, "runs", run_id), destination / run_id)
            print("pulled", run_id)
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
            code = ("import json,os,psutil,shutil; m=psutil.virtual_memory();"
                    "print(json.dumps({'cpu':os.cpu_count(),'load':os.getloadavg(),"
                    "'available_gb':round(m.available/2**30,2),"
                    "'disk_free_gb':round(shutil.disk_usage('.').free/2**30,2),"
                    "'active_training':[(p.pid,' '.join(p.info.get('cmdline') or [])[:180]) "
                    "for p in psutil.process_iter(['cmdline']) if any('run_experiment.py' in x "
                    "or 'surrogate_round6_replay' in x for x in (p.info.get('cmdline') or []))]}))")
            print(run(client, "cd " + shlex.quote(REMOTE) + " && " + PYTHON +
                      " -c " + shlex.quote(code), timeout=30))
        elif args.mode == "push":
            push(client, args.args or FILES)
        elif args.mode == "launch":
            config, run_id = args.args
            assert config.startswith(PREFIX) and run_id.startswith("surrogate_round6_")
            content = json.loads((ROOT / config).read_text(encoding="utf-8"))
            assert content["arguments"].get("workers", 1) <= 7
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
                    "for p in sorted((root/'runs').glob('surrogate_round6_*')):\n"
                    " if not p.is_dir():continue\n"
                    " f=p/'metrics.csv';g=p/'checkpoints/progress.json';"
                    "out.append({'id':p.name,'marker':next((x for x in ['DONE','FAILED'] "
                    "if (p/x).exists()),'RUNNING'),"
                    "'rows':sum(1 for _ in f.open())-1 if f.exists() else 0,"
                    "'cell_checkpoints':len(list((p/'checkpoints/cells').glob('*.json'))) "
                    "if (p/'checkpoints/cells').exists() else 0,"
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
