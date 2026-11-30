"""Drive the group5 follow-up on the 5090 server workspace (sftp + ssh).

Actions
  upload     push the group5 CSV and the remote feature script to the workspace
  features   start the sharded NUPACK M/J feature computation in the background
  status     report whether the features file is complete
  pull-feat  download the merged features npz

Credentials come from .vscode/sftp.json and are never printed.
"""
import json
import posixpath
import socket
import sys
import warnings
from pathlib import Path

import paramiko

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
CFG = json.load(open(ROOT / ".vscode" / "sftp.json", encoding="utf-8"))
REMOTE = "/home/hzeng/project/FAD_clean/workspaces/FAD_SPEARMAN055_20261110"
WORK = REMOTE + "/reports/spearman055_20261110/group5_20261123"
CSV = ROOT / "data/measurement_returns/group5_20261123/new_unique_2361.csv"
SCRIPT = ROOT / "tools/remote_group5_features_20261123.py"
PYTHON = "/home/hzeng/envs/nupack_env_py39/bin/python"


def connect():
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(30)
    sock.connect((CFG["host"], 22))
    tr = paramiko.Transport(sock)
    tr.start_client(timeout=30)
    tr.auth_password(CFG["username"], CFG["password"])
    client = paramiko.SSHClient()
    client._transport = tr
    return client


def run(client, cmd, timeout=600):
    _, out, err = client.exec_command(cmd, timeout=timeout)
    return out.read().decode("utf-8", "replace") + err.read().decode("utf-8", "replace")


def mkdirs(sftp, remote_dir):
    current = ""
    for part in remote_dir.strip("/").split("/"):
        current += "/" + part
        try:
            sftp.stat(current)
        except OSError:
            sftp.mkdir(current)


def upload(client):
    sftp = client.open_sftp()
    try:
        mkdirs(sftp, WORK + "/input")
        mkdirs(sftp, WORK + "/features")
        sftp.put(str(CSV), WORK + "/input/group5_new_unique_2361.csv")
        sftp.put(str(SCRIPT), REMOTE + "/tools/group5_features_20261123.py")
    finally:
        sftp.close()
    print("uploaded", CSV.name, "->", WORK + "/input/")


def features(client):
    cmd = (f"cd {REMOTE} && mkdir -p {WORK}/features && "
           f"nohup {PYTHON} -B tools/group5_features_20261123.py "
           f"{WORK}/input/group5_new_unique_2361.csv {WORK}/features/group5_mj.npz 24 "
           f"> {WORK}/features/run.log 2>&1 & echo started $!")
    print(run(client, cmd))


def status(client):
    print(run(client, f"ls -la {WORK}/features; tail -3 {WORK}/features/run.log "
                      f"2>/dev/null; pgrep -af group5_features_20261123 | head -3"))


def pull_features(client):
    sftp = client.open_sftp()
    out = ROOT / "reports/group5_added_model_20261123"
    out.mkdir(parents=True, exist_ok=True)
    target = out / "group5_mj.npz"
    sftp.get(WORK + "/features/group5_mj.npz", str(target))
    sftp.close()
    print("pulled", target, target.stat().st_size, "bytes")


def main():
    action = sys.argv[1] if len(sys.argv) > 1 else "status"
    client = connect()
    try:
        if action == "upload":
            upload(client)
        elif action == "features":
            features(client)
        elif action == "status":
            status(client)
        elif action == "pull-feat":
            pull_features(client)
        else:
            raise SystemExit("unknown action " + action)
    finally:
        client.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
