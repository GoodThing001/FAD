"""Run bounded round-twelve preparation and synthetic-label feasibility only."""
from __future__ import annotations
import argparse
from pathlib import Path
import shlex
import time
from sync_remote import connect, _mkdirs

ROOT=Path(__file__).resolve().parents[1]
REMOTE="/home/hzeng/project/FAD_REFRESH_20261021"
PYTHON="/home/hzeng/envs/FAD_env/bin/python"
SCRIPT="scripts/reproduction/tabpfn_round12_preflight_20261025.py"
REPORT="reports/tabpfn_round12_20261025/preflight"


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=("resources","prepare","forward","forward_cache","pull","pull_cache","pull_source"))
    args=parser.parse_args()
    client=connect()
    try:
        sftp=client.open_sftp(); local=ROOT/REPORT; local.mkdir(parents=True,exist_ok=True)
        if args.mode in ("pull","pull_cache"):
            report=REPORT if args.mode=="pull" else "reports/tabpfn_round12_20261025/preflight_train_only_cache"
            local=ROOT/report;local.mkdir(parents=True,exist_ok=True)
            for name in sftp.listdir(REMOTE+"/"+report):
                if name.endswith(".json") or name.endswith(".npz"):
                    sftp.get(REMOTE+"/"+report+"/"+name,str(local/name));print("pulled",name)
            return
        if args.mode=="pull_source":
            commit="8c58dfef52c40a7b121a7ae90c23cdeef393afeb"
            relative=f"external/tabpfn_round12_20261025/tabpfn-{commit}.zip"
            (ROOT/relative).parent.mkdir(parents=True,exist_ok=True)
            sftp.get(REMOTE+"/"+relative,str(ROOT/relative));print("pulled official source archive")
            import zipfile
            with zipfile.ZipFile(ROOT/relative) as package:
                top=package.namelist()[0].split("/")[0];package.extractall((ROOT/relative).parent)
            ((ROOT/relative).parent/top).rename((ROOT/relative).parent/f"tabpfn-{commit}")
            return
        _mkdirs(sftp,REMOTE+"/scripts/reproduction")
        sftp.put(str(ROOT/SCRIPT),REMOTE+"/"+SCRIPT);sftp.close()
        command="cd "+shlex.quote(REMOTE)+" && env PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TABPFN_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 "+PYTHON+" "+SCRIPT+" "+args.mode
        _,out,err=client.exec_command(command,timeout=900)
        result=out.read().decode("utf-8","replace")+err.read().decode("utf-8","replace")
        code=out.channel.recv_exit_status()
        (local/(time.strftime("%Y%m%dT%H%M%S",time.gmtime())+"_"+args.mode+".log")).write_text(result,encoding="utf-8")
        print(result)
        if code:raise SystemExit(code)
    finally:client.close()


if __name__=="__main__":main()
