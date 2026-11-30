"""Prepare an independent inference environment without changing the base fad env."""
from pathlib import Path
import json,os,subprocess,sys,time,traceback
ROOT=Path(__file__).resolve().parents[3];OUT=ROOT/'reports/rna_round16_columns_3080_20261027'


def main():
    OUT.mkdir(parents=True,exist_ok=True);start=time.time();deadline=start+7200;venv=ROOT/'.venv_tabicl';py=venv/'Scripts/python.exe'
    record={'status':'PREPARING','base_python':sys.executable,'independent_environment':str(venv),'base_modified':False,'model_calls':0,'started_unix':start,'deadline_unix':deadline}
    try:
        assert not venv.exists()
        commands=[[sys.executable,'-m','venv','--system-site-packages',str(venv)],
            [str(py),'-m','pip','install','--disable-pip-version-check','torch==2.9.1','--index-url','https://download.pytorch.org/whl/cu130'],
            [str(py),'-m','pip','install','--disable-pip-version-check','einops==0.8.1','psutil==7.2.1','tqdm==4.67.1','huggingface-hub==1.9.0','tokenizers==0.22.2']]
        record['commands']=commands
        for index,command in enumerate(commands):
            with (OUT/f'environment_step_{index}.log').open('x',encoding='utf-8') as stream:
                subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT,check=True,timeout=max(1,deadline-time.time()),creationflags=subprocess.CREATE_NO_WINDOW)
        record.update(status='ENVIRONMENT_READY_NO_MODEL_CALLS',elapsed_seconds=time.time()-start)
        (OUT/'environment_ready.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
    except BaseException as exc:
        record.update(status='ENVIRONMENT_PREPARATION_FAILED',reason=repr(exc),traceback=traceback.format_exc(),elapsed_seconds=time.time()-start)
        (OUT/'environment_failed.json').write_text(json.dumps(record,indent=2),encoding='utf-8');raise


if __name__=='__main__':main()
