"""Prepare isolated official ERNIE source and dependencies without model calls."""
from pathlib import Path
import json, os, subprocess, time, traceback

ROOT=Path('/home/hzeng/project/FAD_REFRESH_20261021')
OUT=ROOT/'reports/ernie_round13_feasibility_20261026'
ASSETS=ROOT/'external/ernie_round13_feasibility_20261026'
ENV=Path('/home/hzeng/envs/ernie_round13_feasibility_20261026')
START=time.time();DEADLINE=1792989969  # 2026-10-26 04:46:09 UTC
events=[]

def command(args,cwd=None):
    started=time.time()
    result=subprocess.run(args,cwd=cwd,timeout=max(1,min(1800,DEADLINE-time.time()-120)))
    events.append({'command':args,'seconds':time.time()-started,'exit_code':result.returncode})
    (OUT/'asset_preparation.json').write_text(json.dumps({'status':'PREPARING','events':events},indent=2))
    result.check_returncode()

def main():
    OUT.mkdir(parents=True,exist_ok=True);ASSETS.mkdir(parents=True,exist_ok=False)
    command(['/home/hzeng/envs/FAD_env/bin/python','-m','venv','--system-site-packages',str(ENV)])
    py=str(ENV/'bin/python')
    command(['git','clone','--no-checkout','https://github.com/Bruce-ywj/ERNIE-RNA.git',str(ASSETS/'ERNIE-RNA')])
    command(['git','checkout','43bc06de1088ed03ffd7de918ad4b2c2a3346a43'],cwd=ASSETS/'ERNIE-RNA')
    command([py,'-m','pip','install','pip==24.0'])
    command([py,'-m','pip','install','fairseq==0.12.2','hydra-core==1.0.7','omegaconf==2.0.6','gdown==5.2.0','numpy==1.26.4'])
    command([py,'-m','gdown','1CmNxJxgjDhRoBdlDODFFjDNNzJMHVzmO','-O',str(ASSETS/'ERNIE-RNA_pretrain.pt')])
    command([py,'-c','import fairseq,torch,numpy;print("IMPORT_OK",torch.__version__,numpy.__version__)'])
    (OUT/'asset_preparation.json').write_text(json.dumps({'status':'ASSETS_READY','seconds':time.time()-START,'events':events},indent=2))

if __name__=='__main__':
    try:main()
    except Exception:
        OUT.mkdir(parents=True,exist_ok=True)
        (OUT/'asset_preparation.json').write_text(json.dumps({'status':'FAILED_PREPARATION','seconds':time.time()-START,'error':traceback.format_exc(),'events':events},indent=2))
        raise
