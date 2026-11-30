"""Import independently audited 3080 dock run into 5090 orchestrator's run slot."""
from __future__ import annotations

import hashlib
import json
import posixpath
from datetime import datetime, timezone
from pathlib import Path

from sync_remote import _mkdirs, connect


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'evidence/refresh_20261021/3080/runs/refresh20261021_dock'
AUDIT = ROOT/'reports/dataset_refresh_20261021/dock_3080_prediction_audit.json'
SERVER = '/home/hzeng/project/FAD_REFRESH_20261021'
STAGE = SERVER+'/runs/_incoming_refresh20261021_dock_from_3080'
DEST = SERVER+'/runs/refresh20261021_dock'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def exists(sftp,path):
    try:
        sftp.stat(path)
        return True
    except FileNotFoundError:
        return False


def main():
    audit = json.loads(AUDIT.read_text(encoding='utf-8'))
    assert audit['status']=='PASS' and audit['predictions_verified']==180
    assert (SOURCE/'DONE').exists()
    done = json.loads((SOURCE/'DONE').read_text(encoding='utf-8'))
    assert done['acceptance_ok'] and done['metrics_rows']==180
    manifest = json.loads((SOURCE/'run_manifest.json').read_text(encoding='utf-8'))
    assert manifest['environment']['hostname']==audit['source_host']
    assert 'Windows' in manifest['environment']['platform']
    provenance = {
        'source_machine':audit['source_host'],
        'source_platform':audit['platform'],
        'source_run_id':SOURCE.name,
        'source_run_manifest_sha256':sha((SOURCE/'run_manifest.json').read_bytes()),
        'prediction_audit_sha256':sha(AUDIT.read_bytes()),
        'predictions_verified':180,
        'imported_at_utc':datetime.now(timezone.utc).isoformat(),
        'note':'Imported complete Windows 3080 run after independent prediction audit; not retrained on 5090',
    }
    files={p.relative_to(SOURCE).as_posix():p.read_bytes() for p in SOURCE.rglob('*') if p.is_file()}
    assert len(files)>=396
    files['IMPORTED_FROM_3080.json']=json.dumps(provenance,indent=2).encode('utf-8')

    client=connect()
    try:
        sftp=client.open_sftp()
        try:
            if exists(sftp,DEST):
                raise RuntimeError('Destination dock run already exists; refusing import')
            _mkdirs(sftp,STAGE)
            for rel, data in files.items():
                remote=posixpath.join(STAGE,rel)
                _mkdirs(sftp,posixpath.dirname(remote))
                if exists(sftp,remote):
                    with sftp.open(remote,'rb') as f:
                        if sha(f.read())!=sha(data):
                            raise RuntimeError(f'Staging file mismatch: {rel}')
                else:
                    with sftp.open(remote,'wb') as f:
                        f.write(data)
                with sftp.open(remote,'rb') as f:
                    assert sha(f.read())==sha(data),rel
            assert exists(sftp,STAGE+'/DONE')
            if exists(sftp,DEST):
                raise RuntimeError('Destination created during upload; refusing import')
            sftp.rename(STAGE,DEST)
            with sftp.open(DEST+'/IMPORTED_FROM_3080.json','rb') as f:
                assert json.loads(f.read())['prediction_audit_sha256']==provenance['prediction_audit_sha256']
            print(json.dumps({'imported':SOURCE.name,'files':len(files),'destination':DEST,
                              'source_machine':provenance['source_machine'],'audit':'PASS'}))
        finally:
            sftp.close()
    finally:
        client.close()


if __name__=='__main__':
    main()
