"""Complete the independent environment from the identical official Windows wheel."""
from pathlib import Path
import json,subprocess,sys,time,traceback
ROOT=Path(__file__).resolve().parents[3];OUT=ROOT/'reports/rna_round16_columns_3080_20261027'


def main():
    folder=OUT/'environment_local_wheel';folder.mkdir(exist_ok=False)
    original_start=(OUT/'environment_step_0.log').stat().st_mtime;deadline=original_start+7200
    py=ROOT/'.venv_tabicl/Scripts/python.exe';wheel=ROOT/'external/runtime_assets_3080_20261027/torch-2.9.1+cu130-cp310-cp310-win_amd64.whl'
    start=time.time();record={'started_unix':start,'original_preparation_start_unix':original_start,'unchanged_deadline_unix':deadline,
      'official_wheel_path':str(wheel),'original_environment_modified':False,'model_calls':0}
    try:
        assert wheel.exists() and py.exists() and time.time()<deadline
        commands=[[str(py),'-m','pip','install','--disable-pip-version-check',str(wheel),'--index-url','https://pypi.org/simple'],
          [str(py),'-m','pip','install','--disable-pip-version-check','einops==0.8.1','psutil==7.2.1','tqdm==4.67.1','huggingface-hub==1.9.0','tokenizers==0.22.2']]
        record['commands']=commands
        for j,command in enumerate(commands):
            with (folder/f'step{j}.log').open('x',encoding='utf-8') as log:
                subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=max(1,deadline-time.time()),creationflags=subprocess.CREATE_NO_WINDOW)
        record.update(status='ENVIRONMENT_READY_NO_MODEL_CALLS',elapsed_seconds=time.time()-start,cumulative_preparation_wall_seconds=time.time()-original_start)
        (folder/'ready.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
    except BaseException as exc:
        record.update(status='ENVIRONMENT_PREPARATION_FAILED',error=repr(exc),traceback=traceback.format_exc(),elapsed_seconds=time.time()-start)
        (folder/'FAILED.json').write_text(json.dumps(record,indent=2),encoding='utf-8');raise


if __name__=='__main__':main()
