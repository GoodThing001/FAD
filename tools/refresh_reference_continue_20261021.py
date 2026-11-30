"""Continue frozen reference selection after audited new-run development recovery."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pandas as pd

from refresh_reference_orchestrate_20261021 import REPORT, ROOT, run_stage, select_confirmation


RECOVERY = 'refresh20261021_reference_development_recovery1'


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    run = ROOT / 'runs' / RECOVERY
    approval_path = REPORT / 'recovery_independent_audit_approval.json'
    assert (run / 'DONE').exists() and approval_path.exists()
    assert not (REPORT / 'COMPLETE.json').exists()
    assert not (REPORT / 'driver.lock').exists()
    approval = json.loads(approval_path.read_text(encoding='utf-8'))
    assert approval['run_id'] == RECOVERY and approval['audit_status'] == 'PASS'
    assert approval['metrics_sha256'] == digest(run / 'metrics.csv')
    assert approval['fingerprint_sha256'] == digest(run / 'checkpoints/fingerprint.json')
    assert approval['manifest_sha256'] == digest(run / 'run_manifest.json')
    assert approval['done_sha256'] == digest(run / 'DONE')
    for rel, expected in json.loads((REPORT / 'deployed_manifest.json').read_text()).items():
        assert digest(ROOT / rel) == expected, rel

    lock = REPORT / 'continuation.lock'
    with lock.open('x') as stream:
        stream.write(str(os.getpid()))
    try:
        dev = pd.read_csv(run / 'metrics.csv')
        assert len(dev) == 1440
        recipes = select_confirmation(dev)
        confirmation = run_stage('confirmation') if recipes else None
        result = {
            'status': 'DONE',
            'feature_run': 'runs/refresh20261021_reference_features',
            'development_run': 'runs/' + RECOVERY,
            'original_incomplete_run': 'runs/refresh20261021_reference_development',
            'original_parent_failure_retained': 'reports/reference_addition_20261021/FAILED.json',
            'independent_audit_approval': approval_path.relative_to(ROOT).as_posix(),
            'development_rows': len(dev),
            'confirmation_run': confirmation.relative_to(ROOT).as_posix() if confirmation else None,
            'confirmation_rows': 100 * len(recipes),
            'scope': 'New 149nt reference supplement; provisional NUPACK 30C',
        }
        (REPORT / 'COMPLETE.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    except Exception as error:
        (REPORT / 'CONTINUATION_FAILED.json').write_text(
            json.dumps({'error': str(error)}, indent=2), encoding='utf-8')
        raise
    finally:
        lock.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
