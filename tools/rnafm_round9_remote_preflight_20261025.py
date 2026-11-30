"""Run only the round-nine label-free preparation checks on the isolated server."""
from __future__ import annotations

import argparse
from pathlib import Path
import shlex
import time

from sync_remote import _mkdirs, connect


ROOT = Path(__file__).resolve().parents[1]
REMOTE = "/home/hzeng/project/FAD_REFRESH_20261021"
PYTHON = "/home/hzeng/envs/FAD_env/bin/python"
SCRIPT = "scripts/reproduction/rnafm_round9_preflight_20261025.py"
REPORT = "reports/rnafm_round9_20261025/preflight"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("resources", "prepare", "forward", "transfer_weight", "pull"))
    args = parser.parse_args()
    client = connect()
    try:
        sftp = client.open_sftp()
        if args.mode == "transfer_weight":
            relative = "external/rnafm_round9_20261025/RNA-FM_pretrained.pth"
            _mkdirs(sftp, REMOTE+"/external/rnafm_round9_20261025")
            sftp.put(str(ROOT/relative), REMOTE+"/"+relative)
            sftp.close()
            print("transferred official public round-nine weight")
        elif args.mode != "pull":
            _mkdirs(sftp, REMOTE+"/scripts/reproduction")
            sftp.put(str(ROOT / SCRIPT), REMOTE+"/"+SCRIPT)
            sftp.close()
            command = "cd " + shlex.quote(REMOTE) + " && env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 " + PYTHON + " " + SCRIPT + " " + args.mode
            _, stdout, stderr = client.exec_command(command, timeout=900 if args.mode == "prepare" else 180)
            output = stdout.read().decode("utf-8", "replace")+stderr.read().decode("utf-8", "replace")
            exit_code = stdout.channel.recv_exit_status()
            destination = ROOT / REPORT
            destination.mkdir(parents=True, exist_ok=True)
            (destination / (time.strftime("%Y%m%dT%H%M%S", time.gmtime())+"_"+args.mode+".log")).write_text(output, encoding="utf-8")
            print(output)
            if exit_code:
                raise SystemExit(exit_code)
        else:
            destination = ROOT / REPORT
            destination.mkdir(parents=True, exist_ok=True)
            for name in sftp.listdir(REMOTE+"/"+REPORT):
                if name.endswith(".json"):
                    sftp.get(REMOTE+"/"+REPORT+"/"+name, str(destination/name))
                    print("pulled", name)
            sftp.close()
    finally:
        client.close()


if __name__ == "__main__":
    main()
