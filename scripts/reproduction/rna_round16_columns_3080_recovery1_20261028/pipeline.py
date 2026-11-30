"""Hidden launch wrapper retaining the experiment runner's stdout."""
import json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from scripts.reproduction.rna_round16_columns_3080_recovery1_20261028.common import CFG,OUT,write,TAG


def main():
    limits=json.loads((CFG/'recovery_limits.json').read_text(encoding='utf-8'))
    assert not (ROOT/'runs'/limits['new_run_id']).exists() and time.time()<limits['original_deadline_unix']
    with (OUT/'runner.log').open('x',encoding='utf-8') as log:
        process=subprocess.Popen([sys.executable,'-X','utf8','-B','scripts/run_experiment.py',
            'configs/experiments/'+TAG+'/execution.json','--run-id',limits['new_run_id']],cwd=ROOT,
            stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
        write(OUT/'launch_receipt.json',{'wrapper_pid':os.getpid(),'runner_pid':process.pid,'run_id':limits['new_run_id'],
            'started_unix':time.time(),'original_start_unix':limits['original_start_unix'],'deadline_unix':limits['original_deadline_unix']})
        return process.wait()


if __name__=='__main__':sys.exit(main())
