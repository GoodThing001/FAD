"""Read-only monitoring of the recording-layer recovery run only."""
from pathlib import Path
import base64,json,sys
from fmn_round16_snapshot_20261027 import REMOTE_CODE
from rna_round16_3080_remote_20261027 import connect,powershell,REMOTE

ROOT=Path(__file__).resolve().parents[1];TAG='rna_round16_columns_3080_recovery1_20261028'


def main():
    code=REMOTE_CODE
    values={'ROOT_LITERAL':REMOTE,'TAG_LITERAL':TAG,'DEV_LITERAL':'background','MARKER_LITERAL':'COMPLETE.json','SERVER_LITERAL':'3080',
        'PROGRESS_NAMES':['worker0_progress.json','worker1_progress.json','resources.json','processes.json'],
        'FILE_NAMES':['background/FAILED.json','background/worker0_FAILED.json','background/worker1_FAILED.json','background/COMPLETE.json',
            'stage_decision.json','reuse_admission.json','recording_checks.json','cumulative_call_ledger.json'],
        'PROCESS_TAGS':[TAG]}
    for k,v in values.items():code=code.replace(k,repr(v))
    client=connect()
    try:
        encoded=base64.b64encode(code.encode('utf-8')).decode('ascii')
        python=REMOTE+r'\.venv_tabicl\Scripts\python.exe'
        command="& '"+python+"' -X utf8 -B -c \"import base64;exec(base64.b64decode('"+encoded+"'))\""
        result=powershell(client,command)
        assert result['exit_code']==0,result['stderr']
        value=json.loads(result['stdout']);folder=ROOT/'reports/fmn_round16_recovery1_monitor_20261028';folder.mkdir(exist_ok=True)
        path=folder/('3080_'+str(int(value['sample_unix']))+'.json');path.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
        print(json.dumps({'snapshot':str(path),'data':value},ensure_ascii=True))
    finally:client.close()


if __name__=='__main__':main()
