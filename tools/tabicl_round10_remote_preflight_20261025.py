"""Run only the round-ten preparation and synthetic-label feasibility modes."""
from __future__ import annotations

import argparse
from pathlib import Path
import shlex
import time

from sync_remote import _mkdirs,connect

ROOT=Path(__file__).resolve().parents[1]
REMOTE="/home/hzeng/project/FAD_REFRESH_20261021"
PYTHON="/home/hzeng/envs/FAD_env/bin/python"
SCRIPT="scripts/reproduction/tabicl_round10_preflight_20261025.py"
REPORT="reports/tabicl_round10_20261025/preflight"


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=("resources","prepare","forward","pull","transfer_weight"))
    args=parser.parse_args()
    client=connect()
    try:
        sftp=client.open_sftp()
        local=ROOT/REPORT
        local.mkdir(parents=True,exist_ok=True)
        if args.mode=="transfer_weight":
            relative="external/tabicl_round10_20261025/tabicl-regressor-v2-20260212.ckpt"
            _mkdirs(sftp,REMOTE+"/external/tabicl_round10_20261025")
            sftp.put(str(ROOT/relative),REMOTE+"/"+relative)
            sftp.close()
            print("transferred pinned official regression checkpoint")
            return
        if args.mode=="pull":
            for name in sftp.listdir(REMOTE+"/"+REPORT):
                if name.endswith(".json"):
                    sftp.get(REMOTE+"/"+REPORT+"/"+name,str(local/name))
                    print("pulled",name)
            sftp.close()
            return
        _mkdirs(sftp,REMOTE+"/scripts/reproduction")
        sftp.put(str(ROOT/SCRIPT),REMOTE+"/"+SCRIPT)
        sftp.close()
        command="cd "+shlex.quote(REMOTE)+" && env PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 "+PYTHON+" "+SCRIPT+" "+args.mode
        _,out,err=client.exec_command(command,timeout=900)
        result=out.read().decode("utf-8","replace")+err.read().decode("utf-8","replace")
        code=out.channel.recv_exit_status()
        (local/(time.strftime("%Y%m%dT%H%M%S",time.gmtime())+"_"+args.mode+".log")).write_text(result,encoding="utf-8")
        print(result)
        if code:
            raise SystemExit(code)
    finally:
        client.close()


if __name__=="__main__":
    main()
