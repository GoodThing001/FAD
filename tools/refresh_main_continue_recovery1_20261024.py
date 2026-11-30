"""Continue frozen main training from audited development stages."""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import pandas as pd

from refresh_orchestrate_20261021 import ROOT, start, wait, verify_deployment


RECOVERY = 'refresh20261021_structure_recovery1'
APPROVAL = ROOT / 'reports/main_recovery_approval_20261022.json'
KEY = ['model', 'features', 'selector', 'target']


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_or_match(path: Path, obj: dict) -> None:
    payload = json.dumps(obj, indent=2).encode('utf-8')
    if path.exists():
        assert path.read_bytes() == payload, f'Frozen output differs: {path}'
    else:
        path.write_bytes(payload)


def validate_inputs() -> dict:
    approval = json.loads(APPROVAL.read_text(encoding='utf-8'))
    assert approval['status'] == 'PASS'
    structure = ROOT / 'runs' / RECOVERY
    selection = ROOT / 'runs/refresh20261021_selection'
    assert (structure / 'DONE').exists() and (selection / 'DONE').exists()
    for path, key in [
        (structure / 'DONE', 'structure_done_sha256'),
        (structure / 'metrics.csv', 'structure_metrics_sha256'),
        (structure / 'checkpoints/fingerprint.json', 'structure_fingerprint_sha256'),
        (structure / 'run_manifest.json', 'structure_manifest_sha256'),
        (selection / 'DONE', 'selection_done_sha256'),
        (selection / 'metrics.csv', 'selection_metrics_sha256'),
        (selection / 'IMPORTED_FROM_3080.json', 'selection_provenance_sha256'),
    ]:
        assert digest(path) == approval[key], key
    imported = json.loads((selection / 'IMPORTED_FROM_3080.json').read_text(encoding='utf-8'))
    assert imported['source_run_id'] == 'refresh20261021_selection_3080_serial'
    assert imported['undefined_spearman_cells'] == 60
    assert imported['not_retrained_on_5090']
    assert (ROOT / 'runs/refresh20261021_sequence/DONE').exists()
    assert (ROOT / 'runs/refresh20261021_gpu_sequence/DONE').exists()
    assert (ROOT / 'runs/refresh20261021_gpu_structure/DONE').exists()
    assert (ROOT / 'runs/refresh20261021_dock/DONE').exists()
    return approval


def freeze() -> dict:
    paths = [ROOT / 'runs/refresh20261021_sequence/metrics.csv',
             ROOT / 'runs' / RECOVERY / 'metrics.csv',
             ROOT / 'runs/refresh20261021_selection/metrics.csv']
    sequence, structure, selection = [pd.read_csv(path) for path in paths]
    assert (len(sequence), len(structure), len(selection)) == (3600, 3840, 1080)
    missing = selection[selection.spearman.isna()]
    assert len(missing) == 60
    assert set(missing.model) == {'SVR'} and set(missing.target) == {'rank'}
    assert set(missing.features) == {'PKWEN'}
    assert set(missing.selector) == {'all', 'spearman', 'mi', 'tree'}
    assert not sequence.spearman.isna().any() and not structure.spearman.isna().any()
    # The audited Windows predictions for these cells are constant. The
    # original metric CSV is retained; zero gives a full 30-seed score rather
    # than silently averaging the 15 defined seeds.
    selection = selection.copy()
    selection.loc[selection.spearman.isna(), 'spearman'] = 0.0
    overlap = selection.merge(structure[['seed'] + KEY], on=['seed'] + KEY, how='inner')
    assert len(overlap) == 90
    assert set(overlap.model) == {'ET', 'XGB', 'SVR'}
    assert set(overlap.features) == {'PKWEN'}
    assert set(overlap.selector) == {'all'} and set(overlap.target) == {'raw'}
    overlap_index = overlap.set_index(['seed'] + KEY).index
    selection = selection[~selection.set_index(['seed'] + KEY).index.isin(overlap_index)]
    dev = pd.concat([sequence, structure, selection], ignore_index=True)
    assert not dev.duplicated(['seed'] + KEY).any()
    assert len(dev) == 8430 and dev.spearman.notna().all()
    means = dev.groupby(KEY, as_index=False).agg(
        spearman=('spearman', 'mean'), n=('seed', 'nunique'))
    assert (means.n == 30).all()
    means = means.sort_values(['spearman'] + KEY,
                              ascending=[False, True, True, True, True])
    recipes = means.head(3)[KEY].to_dict('records')
    for baseline in [
        {'model': 'RF', 'features': 'P', 'selector': 'all', 'target': 'raw'},
        {'model': 'XGB', 'features': 'P', 'selector': 'all', 'target': 'raw'},
    ]:
        if baseline not in recipes:
            recipes.append(baseline)
    report = ROOT / 'reports'
    frozen = {
        'recipes': recipes,
        'selection_rule': 'Top three complete 30-seed development mean Spearman; two fixed P baselines; no confirmation outcomes used',
        'development_rows': len(dev),
        'overlap_resolution': '90 PKWEN/all/raw cells shared by structure and selection use the structure result once',
        'structure_source_run': RECOVERY,
        'selection_source_run': 'refresh20261021_selection_3080_serial',
        'undefined_spearman_policy': '60 audited constant-prediction SVR/rank cells scored zero for ranking; original CSV retained',
        'independent_audit_approval': APPROVAL.relative_to(ROOT).as_posix(),
    }
    write_or_match(report / 'frozen_recipes.json', frozen)
    leaderboard = report / 'development_leaderboard.csv'
    csv = means.to_csv(index=False).encode('utf-8')
    if leaderboard.exists():
        assert leaderboard.read_bytes() == csv
    else:
        leaderboard.write_bytes(csv)
    template = json.loads((ROOT / 'configs/experiments/refresh_20261021/sequence.json').read_text(encoding='utf-8'))
    for phase, seeds, seed_start in [('confirmation', 100, 22001), ('motif', 30, 23001)]:
        config = json.loads(json.dumps(template))
        config['name'] = 'refresh_' + phase
        config['arguments'].update({
            'phase': phase,
            'features': 'data/features/refresh_20261021/nupack.csv',
            'recipes': 'reports/frozen_recipes.json',
            'seeds': seeds,
            'seed-start': seed_start,
        })
        config['acceptance']['expected_rows'] = len(recipes) * seeds
        write_or_match(ROOT / f'configs/experiments/refresh_20261021/{phase}.json', config)
    return frozen


def main() -> None:
    verify_deployment()
    lock = ROOT / 'reports/main_continuation_recovery1.lock'
    with lock.open('x') as stream:
        stream.write(str(os.getpid()))
    try:
        approval = validate_inputs()
        frozen = freeze()
        for stage in ['confirmation', 'motif', 'dock']:
            process = start(stage)
            wait(stage, process)
        marker = {
            'status': 'training_complete_report_pending',
            'completed_at_utc_epoch': time.time(),
            'recovery_run': RECOVERY,
            'selection_import': 'refresh20261021_selection_3080_serial',
            'dock_import': 'refresh20261021_dock',
            'audit_approval_sha256': digest(APPROVAL),
            'frozen_recipes_sha256': digest(ROOT / 'reports/frozen_recipes.json'),
            'confirmation_rows': 100 * len(frozen['recipes']),
            'motif_rows': 30 * len(frozen['recipes']),
            'original_orchestrator_failure_retained': 'reports/ORCHESTRATOR_FAILED.json',
        }
        write_or_match(ROOT / 'reports/MAIN_TRAINING_COMPLETE.json', marker)
    except Exception as error:
        (ROOT / 'reports/MAIN_CONTINUATION_RECOVERY1_FAILED.json').write_text(
            json.dumps({'error': str(error), 'at': time.time()}, indent=2),
            encoding='utf-8')
        raise
    finally:
        lock.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
