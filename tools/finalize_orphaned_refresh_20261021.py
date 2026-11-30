"""Mark a still-running child run complete only after its independent audit passes."""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from sync_remote import connect, run
from refresh_remote_20261021 import REMOTE


ROOT=Path(__file__).resolve().parents[1]
STAGES={
    'structure':{'run':'refresh20261021_structure','pid':3076285,'expected':3840,
                 'command':'refresh_benchmark_20261021.py',
                 'audit':'reports/dataset_refresh_20261021/refresh20261021_structure_prediction_audit.json',
                 'failure':'reports/ORCHESTRATOR_FAILED.json'},
}


def sha(data):return hashlib.sha256(data).hexdigest()


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=STAGES);a=p.parse_args();spec=STAGES[a.stage]
    local=ROOT/'evidence/refresh_20261021/runs'/spec['run']
    audit=ROOT/spec['audit']
    result=json.loads(audit.read_text(encoding='utf-8'))
    assert result['status']=='PASS' and result['run_id']==spec['run']
    count=result.get('prediction_files',result.get('predictions_verified'))
    assert count==spec['expected'] and result['done_marker_present'] is False
    assert not (local/'DONE').exists()
    assert sum(1 for _ in open(local/'metrics.csv',encoding='utf-8'))-1==spec['expected']
    local_metrics_sha=sha((local/'metrics.csv').read_bytes())
    local_fp_sha=sha((local/'checkpoints/fingerprint.json').read_bytes())
    failure=ROOT/'evidence/refresh_20261021'/spec['failure']
    assert failure.exists()
    provenance={
        'stage':a.stage,'run_id':spec['run'],'orphan_training_pid':spec['pid'],
        'supervisor_failure_sha256':sha(failure.read_bytes()),
        'independent_audit_sha256':sha(audit.read_bytes()),
        'metrics_sha256':local_metrics_sha,'fingerprint_sha256':local_fp_sha,
        'verified_predictions':count,'reconciled_at_utc':datetime.now(timezone.utc).isoformat(),
        'observation':'Original runner exited after SIGKILL, but child continued; child exit code was not observable',
    }
    done={'completed_at':provenance['reconciled_at_utc'],'return_code':None,
          'metrics_exists':True,'metrics_rows':count,'expected_rows':count,
          'acceptance_ok':True,'expected_marker':'DONE','expected_exit_code':0,
          'recovered_after_supervisor_loss':True,'recovery_provenance':'SUPERVISOR_RECOVERY.json'}
    client=connect()
    try:
        sftp=client.open_sftp()
        try:
            process=run(client,f'ps -p {spec["pid"]} -o args=',timeout=10)
            if spec['command'] in process and spec['run'] in process:
                raise RuntimeError('Original training child is still active; refusing completion marker')
            remote=REMOTE+'/runs/'+spec['run']
            for name in ('DONE','FAILED','SUPERVISOR_RECOVERY.json'):
                try:
                    sftp.stat(remote+'/'+name)
                except FileNotFoundError:
                    continue
                raise RuntimeError(f'Remote terminal or recovery marker already exists: {name}')
            with sftp.open(remote+'/metrics.csv','rb') as f:
                assert sha(f.read())==local_metrics_sha,'Metrics changed after local audit'
            with sftp.open(remote+'/checkpoints/fingerprint.json','rb') as f:
                assert sha(f.read())==local_fp_sha,'Fingerprint changed after local audit'
            with sftp.open(remote+'/SUPERVISOR_RECOVERY.json','wb') as f:
                f.write(json.dumps(provenance,indent=2).encode('utf-8'))
            with sftp.open(remote+'/DONE','wb') as f:
                f.write(json.dumps(done,indent=2).encode('utf-8'))
            with sftp.open(remote+'/DONE','rb') as f:
                assert json.loads(f.read())['recovered_after_supervisor_loss']
            print(json.dumps({'stage':a.stage,'run_id':spec['run'],'status':'DONE after independent audit',
                              'verified_predictions':count}))
        finally:sftp.close()
    finally:client.close()


if __name__=='__main__':main()
