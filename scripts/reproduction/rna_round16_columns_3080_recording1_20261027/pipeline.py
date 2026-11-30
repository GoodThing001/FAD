"""Saved-evidence review followed by the authorized finite column matrix."""
from pathlib import Path
import json,os,subprocess,sys,time,traceback
ROOT=Path(__file__).resolve().parents[3];TAG='rna_round16_columns_3080_20261027';OUT=ROOT/'reports'/TAG


def main():
    env=dict(os.environ,PYTHONUTF8='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    try:
        for phase in ['saved_review_recording1','background_recording1']:
            command=[sys.executable,'-B','scripts/run_experiment.py',f'configs/experiments/{TAG}/{phase}.json','--run-id',TAG+'_'+phase]
            with (OUT/(phase+'_runner.log')).open('x',encoding='utf-8') as log:
                subprocess.run(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True,creationflags=subprocess.CREATE_NO_WINDOW)
        (OUT/'recording1/pipeline_complete.json').write_text(json.dumps({'status':'COMPLETE_COLUMN_SUBSET','original_full_round_complete':False,'time_unix':time.time()}),encoding='utf-8')
    except BaseException as exc:
        path=OUT/'recording1_pipeline_failed.json';path.write_text(json.dumps({'status':'STOPPED_NO_RETRY','error':repr(exc),'traceback':traceback.format_exc(),'time_unix':time.time()},indent=2),encoding='utf-8');raise


if __name__=='__main__':main()
