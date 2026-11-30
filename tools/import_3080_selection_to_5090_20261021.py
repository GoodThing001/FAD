"""Import an audited Windows serial run into the frozen selection stage slot."""
from __future__ import annotations

import hashlib
import json
import posixpath
from datetime import datetime, timezone
from pathlib import Path

from sync_remote import _mkdirs, connect


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'evidence/refresh_20261021/3080/runs/refresh20261021_selection_3080_serial'
AUDIT = ROOT/'reports/dataset_refresh_20261021/selection_3080_prediction_audit.json'
SERVER = '/home/hzeng/project/FAD_REFRESH_20261021'
STAGE = SERVER+'/runs/_incoming_refresh20261021_selection_from_3080'
DEST = SERVER+'/runs/refresh20261021_selection'


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def exists(sftp, path: str) -> bool:
    try:
        sftp.stat(path)
        return True
    except FileNotFoundError:
        return False


def main() -> None:
    audit = json.loads(AUDIT.read_text(encoding='utf-8'))
    assert audit['status']=='PASS_WITH_UNDEFINED_SPEARMAN' and audit['run_id']==SOURCE.name
    assert audit['undefined_spearman_cells']==60
    assert audit['predictions_verified']==1080 and audit['exact_split_replays']==30
    assert (SOURCE/'DONE').exists()
    done = json.loads((SOURCE/'DONE').read_text(encoding='utf-8'))
    assert done['acceptance_ok'] and done['return_code']==0 and done['metrics_rows']==1080
    manifest = json.loads((SOURCE/'run_manifest.json').read_text(encoding='utf-8'))
    assert manifest['run_id']==SOURCE.name and manifest['environment']['hostname']==audit['source_host']
    assert 'Windows' in manifest['environment']['platform']
    cfg = json.loads((SOURCE/'config.json').read_text(encoding='utf-8'))
    original = json.loads((ROOT/'configs/experiments/refresh_20261021/selection.json').read_text(encoding='utf-8'))
    assert cfg['arguments']['workers']==1 and original['arguments']['workers']==4
    assert cfg['acceptance']==original['acceptance']
    for key,value in original['arguments'].items():
        if key!='workers':
            assert cfg['arguments'][key]==value,key
    provenance = {
        'source_machine':audit['source_host'],
        'source_platform':audit['platform'],
        'source_run_id':SOURCE.name,
        'destination_stage_slot':'refresh20261021_selection',
        'source_run_manifest_sha256':digest((SOURCE/'run_manifest.json').read_bytes()),
        'prediction_audit_sha256':digest(AUDIT.read_bytes()),
        'predictions_verified':1080,
        'undefined_spearman_cells':60,
        'undefined_policy':'Retain original NaNs in immutable source; corrected downstream ranking must score audited constant-prediction cells as zero',
        'execution_difference':'Windows 3080 with one worker; model recipes, data, split seeds and source code match the frozen 5090 selection config',
        'imported_at_utc':datetime.now(timezone.utc).isoformat(),
        'not_retrained_on_5090':True,
    }
    files={p.relative_to(SOURCE).as_posix():p.read_bytes() for p in SOURCE.rglob('*') if p.is_file()}
    assert len(files)>=2160
    files['IMPORTED_FROM_3080.json']=json.dumps(provenance,indent=2).encode('utf-8')

    client=connect()
    try:
        sftp=client.open_sftp()
        try:
            if exists(sftp,DEST):
                raise RuntimeError('Destination selection stage already exists; refusing import')
            _mkdirs(sftp,STAGE)
            for rel,data in files.items():
                remote=posixpath.join(STAGE,rel)
                _mkdirs(sftp,posixpath.dirname(remote))
                if exists(sftp,remote):
                    with sftp.open(remote,'rb') as stream:
                        if digest(stream.read())!=digest(data):
                            raise RuntimeError(f'Staging mismatch: {rel}')
                else:
                    with sftp.open(remote,'wb') as stream:
                        stream.write(data)
                with sftp.open(remote,'rb') as stream:
                    assert digest(stream.read())==digest(data),rel
            assert exists(sftp,STAGE+'/DONE')
            if exists(sftp,DEST):
                raise RuntimeError('Destination created during transfer; refusing import')
            sftp.rename(STAGE,DEST)
            with sftp.open(DEST+'/IMPORTED_FROM_3080.json','rb') as stream:
                assert json.loads(stream.read())['prediction_audit_sha256']==provenance['prediction_audit_sha256']
            print(json.dumps({'imported':SOURCE.name,'files':len(files),'destination':DEST,
                              'source_machine':provenance['source_machine'],'audit':audit['status']}))
        finally:
            sftp.close()
    finally:
        client.close()


if __name__=='__main__':
    main()
