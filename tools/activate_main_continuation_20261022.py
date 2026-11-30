"""Deploy additive main continuation only after complete local prediction audits."""
from __future__ import annotations

import hashlib
import json
import posixpath
import shlex
from pathlib import Path

from sync_remote import connect, run
from refresh_remote_20261021 import REMOTE, PY


ROOT = Path(__file__).resolve().parents[1]
STRUCTURE = 'refresh20261021_structure_recovery1'
SELECTION = 'refresh20261021_selection'
SOURCE = 'tools/refresh_main_continue_20261022.py'
LAUNCHER_LOG = 'main_continuation_launcher1.log'


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> None:
    local = ROOT / 'evidence/refresh_20261021/runs' / STRUCTURE
    audit_path = ROOT / 'reports/dataset_refresh_20261021' / f'{STRUCTURE}_prediction_audit.json'
    audit = json.loads(audit_path.read_text(encoding='utf-8'))
    assert audit['status'] == 'PASS' and audit['run_id'] == STRUCTURE
    assert audit['prediction_files'] == 3840 and audit['recovered_cells_reverified'] == 640
    assert audit['done_marker_present'] and (local / 'DONE').exists()
    selection_audit_path = ROOT / 'reports/dataset_refresh_20261021/selection_3080_prediction_audit.json'
    selection_audit = json.loads(selection_audit_path.read_text(encoding='utf-8'))
    assert selection_audit['status'] == 'PASS_WITH_UNDEFINED_SPEARMAN'
    assert selection_audit['undefined_spearman_cells'] == 60
    approval = {
        'status': 'PASS',
        'structure_run': STRUCTURE,
        'structure_audit_sha256': digest(audit_path.read_bytes()),
        'structure_done_sha256': digest((local / 'DONE').read_bytes()),
        'structure_metrics_sha256': digest((local / 'metrics.csv').read_bytes()),
        'structure_fingerprint_sha256': digest((local / 'checkpoints/fingerprint.json').read_bytes()),
        'structure_manifest_sha256': digest((local / 'run_manifest.json').read_bytes()),
        'selection_source_run': 'refresh20261021_selection_3080_serial',
        'selection_audit_sha256': digest(selection_audit_path.read_bytes()),
        'selection_done_sha256': digest((ROOT / 'evidence/refresh_20261021/3080/runs/refresh20261021_selection_3080_serial/DONE').read_bytes()),
        'selection_metrics_sha256': digest((ROOT / 'evidence/refresh_20261021/3080/runs/refresh20261021_selection_3080_serial/metrics.csv').read_bytes()),
    }
    client = connect()
    try:
        sftp = client.open_sftp()
        try:
            structure = REMOTE + '/runs/' + STRUCTURE
            selection = REMOTE + '/runs/' + SELECTION
            for path, key in [
                (structure + '/DONE', 'structure_done_sha256'),
                (structure + '/metrics.csv', 'structure_metrics_sha256'),
                (structure + '/checkpoints/fingerprint.json', 'structure_fingerprint_sha256'),
                (structure + '/run_manifest.json', 'structure_manifest_sha256'),
                (selection + '/DONE', 'selection_done_sha256'),
                (selection + '/metrics.csv', 'selection_metrics_sha256'),
            ]:
                with sftp.open(path, 'rb') as stream:
                    assert digest(stream.read()) == approval[key], key
            with sftp.open(selection + '/IMPORTED_FROM_3080.json', 'rb') as stream:
                provenance = json.loads(stream.read())
            assert provenance['source_run_id'] == approval['selection_source_run']
            assert provenance['prediction_audit_sha256'] == approval['selection_audit_sha256']
            assert provenance['undefined_spearman_cells'] == 60
            assert provenance['not_retrained_on_5090']
            approval['selection_provenance_sha256'] = digest(
                json.dumps(provenance, indent=2).encode('utf-8'))
            # Hash the exact remote bytes rather than relying on JSON formatting.
            with sftp.open(selection + '/IMPORTED_FROM_3080.json', 'rb') as stream:
                approval['selection_provenance_sha256'] = digest(stream.read())
            for name in ('main_continuation.lock', 'MAIN_TRAINING_COMPLETE.json'):
                try:
                    sftp.stat(REMOTE + '/reports/' + name)
                except FileNotFoundError:
                    continue
                raise RuntimeError(f'Main continuation already active or complete: {name}')
            source_bytes = (ROOT / SOURCE).read_bytes()
            remote_source = posixpath.join(REMOTE, SOURCE)
            try:
                with sftp.open(remote_source, 'rb') as stream:
                    assert stream.read() == source_bytes, 'Refusing to overwrite continuation source'
            except FileNotFoundError:
                sftp.put(str(ROOT / SOURCE), remote_source)
                with sftp.open(remote_source, 'rb') as stream:
                    assert digest(stream.read()) == digest(source_bytes)
            approval_path = REMOTE + '/reports/main_recovery_approval_20261022.json'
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
            f"assert (root/'runs'/{STRUCTURE!r}/'DONE').exists();"
            f"assert (root/'reports/main_recovery_approval_20261022.json').exists();"
            f"assert not (root/'reports/main_continuation.lock').exists();"
            f"assert not (root/'reports/MAIN_TRAINING_COMPLETE.json').exists();"
            f"log=open(root/'reports'/{LAUNCHER_LOG!r},'x');"
            f"p=subprocess.Popen({argv!r},cwd=root,stdin=subprocess.DEVNULL,"
            f"stdout=log,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True);"
            f"print(json.dumps({{'pid':p.pid,'structure_run':{STRUCTURE!r}}}))"
        )
        print(run(client, '/usr/bin/python3 -c ' + shlex.quote(code), timeout=20))
    finally:
        client.close()


if __name__ == '__main__':
    main()
