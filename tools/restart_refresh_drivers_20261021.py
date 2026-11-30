"""Restart frozen stage drivers after orphan children are independently finalized."""
from __future__ import annotations

import argparse
import json
import shlex

from sync_remote import connect, run
from refresh_remote_20261021 import REMOTE, PY


SPECS={
    'main':{'done':'runs/refresh20261021_structure/DONE','lock':'reports/orchestrator.lock',
            'complete':'reports/COMPLETE.json','log':'orchestrator_recovery1.log',
            'script':'tools/refresh_orchestrate_20261021.py'},
}


def main():
    p=argparse.ArgumentParser();p.add_argument('driver',choices=SPECS);a=p.parse_args();s=SPECS[a.driver]
    argv=['nohup','nice','-n','15','env','PYTHONUNBUFFERED=1','OMP_NUM_THREADS=1',
          'OPENBLAS_NUM_THREADS=1','MKL_NUM_THREADS=1',PY,s['script']]
    code=(f"import pathlib,subprocess,json;root=pathlib.Path({REMOTE!r});"
          f"assert (root/{s['done']!r}).exists();"
          f"assert (root/{s['done']!r}).with_name('SUPERVISOR_RECOVERY.json').exists();"
          f"assert not (root/{s['lock']!r}).exists();"
          f"assert not (root/{s['complete']!r}).exists();"
          f"log=open(root/{s['log']!r},'x');"
          f"p=subprocess.Popen({argv!r},cwd=root,stdin=subprocess.DEVNULL,"
          f"stdout=log,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True);"
          f"print(json.dumps({{'driver':{a.driver!r},'pid':p.pid}}))")
    client=connect()
    try:
        print(run(client,'/usr/bin/python3 -c '+shlex.quote(code),timeout=20))
    finally:client.close()


if __name__=='__main__':main()
