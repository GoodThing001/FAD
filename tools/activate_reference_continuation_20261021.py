"""Start reference selection only after a complete local prediction audit."""
from __future__ import annotations

import hashlib
import json
import posixpath
import shlex
from pathlib import Path

from sync_remote import connect, run
from refresh_remote_20261021 import REMOTE, PY


ROOT = Path(__file__).resolve().parents[1]
RUN_ID = 'refresh20261021_reference_development_recovery1'
SOURCE = 'tools/refresh_reference_continue_20261021.py'


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> None:
    local_run = ROOT / 'evidence/refresh_20261021/runs' / RUN_ID
    audit_path = ROOT / 'reports/dataset_refresh_20261021' / f'{RUN_ID}_prediction_audit.json'
    audit = json.loads(audit_path.read_text(encoding='utf-8'))
    assert audit['status'] == 'PASS' and audit['run_id'] == RUN_ID
    assert audit['done_marker_present'] and audit['predictions_verified'] == 1440
    assert (local_run / 'DONE').exists()
    approval = {
        'run_id': RUN_ID,
        'audit_status': 'PASS',
        'audit_sha256': digest(audit_path.read_bytes()),
        'metrics_sha256': digest((local_run / 'metrics.csv').read_bytes()),
        'fingerprint_sha256': digest((local_run / 'checkpoints/fingerprint.json').read_bytes()),
        'manifest_sha256': digest((local_run / 'run_manifest.json').read_bytes()),
        'done_sha256': digest((local_run / 'DONE').read_bytes()),
        'verified_predictions': 1440,
    }
    client = connect()
    try:
        sftp = client.open_sftp()
        try:
            remote_run = REMOTE + '/runs/' + RUN_ID
            for name, key in [
                ('metrics.csv', 'metrics_sha256'),
                ('checkpoints/fingerprint.json', 'fingerprint_sha256'),
                ('run_manifest.json', 'manifest_sha256'),
                ('DONE', 'done_sha256'),
            ]:
                with sftp.open(remote_run + '/' + name, 'rb') as stream:
                    assert digest(stream.read()) == approval[key], f'Remote changed: {name}'
            for name in ('COMPLETE.json', 'continuation.lock'):
                try:
                    sftp.stat(REMOTE + '/reports/reference_addition_20261021/' + name)
                except FileNotFoundError:
                    continue
                raise RuntimeError(f'Reference continuation already active or complete: {name}')

            local_source = (ROOT / SOURCE).read_bytes()
            remote_source = posixpath.join(REMOTE, SOURCE)
            try:
                with sftp.open(remote_source, 'rb') as stream:
                    assert stream.read() == local_source, 'Refusing to overwrite continuation source'
            except FileNotFoundError:
                sftp.put(str(ROOT / SOURCE), remote_source)
                with sftp.open(remote_source, 'rb') as stream:
                    assert digest(stream.read()) == digest(local_source)
            approval_path = REMOTE + '/reports/reference_addition_20261021/recovery_independent_audit_approval.json'
            payload = json.dumps(approval, indent=2).encode('utf-8')
            try:
                with sftp.open(approval_path, 'rb') as stream:
                    assert stream.read() == payload, 'Refusing to replace a different approval'
            except FileNotFoundError:
                with sftp.open(approval_path, 'wb') as stream:
                    stream.write(payload)
            with sftp.open(approval_path, 'rb') as stream:
                assert stream.read() == payload
        finally:
            sftp.close()

        argv = ['nohup', 'nice', '-n', '15', 'env', 'PYTHONUNBUFFERED=1',
                'OMP_NUM_THREADS=1', 'OPENBLAS_NUM_THREADS=1', 'MKL_NUM_THREADS=1',
                PY, SOURCE]
        code = (
            f"import pathlib,subprocess,json;root=pathlib.Path({REMOTE!r});"
            f"assert (root/'runs'/{RUN_ID!r}/'DONE').exists();"
            f"assert (root/'reports/reference_addition_20261021/recovery_independent_audit_approval.json').exists();"
            f"assert not (root/'reports/reference_addition_20261021/driver.lock').exists();"
            f"assert not (root/'reports/reference_addition_20261021/continuation.lock').exists();"
            f"assert not (root/'reports/reference_addition_20261021/COMPLETE.json').exists();"
            f"log=open(root/'reports/reference_addition_20261021/continuation_launcher1.log','x');"
            f"p=subprocess.Popen({argv!r},cwd=root,stdin=subprocess.DEVNULL,"
            f"stdout=log,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True);"
            f"print(json.dumps({{'pid':p.pid,'development_run':{RUN_ID!r}}}))"
        )
        print(run(client, '/usr/bin/python3 -c ' + shlex.quote(code), timeout=20))
    finally:
        client.close()


if __name__ == '__main__':
    main()
