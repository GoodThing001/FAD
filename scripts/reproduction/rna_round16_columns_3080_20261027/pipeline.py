"""One finite preparation-check-development chain; no scheduled polling service."""
from pathlib import Path
import json,os,subprocess,sys,time,traceback
ROOT=Path(__file__).resolve().parents[3];TAG='rna_round16_columns_3080_20261027';OUT=ROOT/'reports'/TAG


def main():
    env=dict(os.environ,PYTHONUTF8='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    try:
        preparation_deadline=(OUT/'environment_step_0.log').stat().st_mtime+7200
        while not (OUT/'environment_ready.json').exists():
            assert not (OUT/'environment_failed.json').exists(),'independent_environment_failed'
            assert time.time()<preparation_deadline,'independent_environment_preparation_boundary'
            time.sleep(2)
        assert (OUT/'environment_ready.json').exists() and not (OUT/'environment_failed.json').exists()
        for phase in ['technical','background']:
            command=[sys.executable,'-B','scripts/run_experiment.py',f'configs/experiments/{TAG}/{phase}.json','--run-id',TAG+'_'+phase]
            with (OUT/(phase+'_runner.log')).open('x',encoding='utf-8') as log:
                subprocess.run(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True,creationflags=subprocess.CREATE_NO_WINDOW)
            if phase=='technical':
                result=json.loads((OUT/'technical/decision.json').read_text(encoding='utf-8'));assert result['status']=='PASS_BOUNDED_TECHNICAL'
        (OUT/'pipeline_complete.json').write_text(json.dumps({'status':'COMPLETE_COLUMN_SUBSET','original_full_round_complete':False,'time_unix':time.time()}),encoding='utf-8')
    except BaseException as exc:
        (OUT/'pipeline_failed.json').write_text(json.dumps({'status':'STOPPED_NO_RETRY','error':repr(exc),'traceback':traceback.format_exc(),'time_unix':time.time()},indent=2),encoding='utf-8');raise


if __name__=='__main__':main()
