"""Continue reference-development cells in a fresh run after its parent died."""
from __future__ import annotations

import argparse
import hashlib
import json
import runpy
import shutil
import sys
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
ORIGINAL = ROOT / 'scripts/reproduction/refresh_reference_benchmark_20261021.py'


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--resume-source', required=True)
    parser.add_argument('--log-dir', required=True)
    args, remaining = parser.parse_known_args()
    source = (ROOT / args.resume_source).resolve()
    target = (ROOT / args.log_dir).resolve()
    assert source.parent == ROOT / 'runs' and target.parent.parent == ROOT / 'runs'
    assert source != target.parent and not target.exists()
    assert not (source / 'DONE').exists()
    assert not (source / 'FAILED').exists()

    old_manifest = json.loads((source / 'run_manifest.json').read_text(encoding='utf-8'))
    old_fp = json.loads((source / 'checkpoints/fingerprint.json').read_text(encoding='utf-8'))
    old_config = json.loads((source / 'config.json').read_text(encoding='utf-8'))
    assert old_manifest['canonical_data']['registry_match']
    assert old_manifest['canonical_data']['sha256'] == old_fp['inputs']['data']
    for key, expected in old_fp['inputs'].items():
        rel = old_config['arguments'][key]
        assert digest(ROOT / rel) == expected, f'Changed input: {rel}'
    for rel, expected in old_fp['sources'].items():
        assert digest(ROOT / rel) == expected, f'Changed source: {rel}'
    assert old_fp['sources']['scripts/reproduction/refresh_reference_benchmark_20261021.py'] == digest(ORIGINAL)
    assert len(old_fp['recipes']) == 48 and len(old_fp['seeds']) == 30

    metrics = pd.read_csv(source / 'metrics.csv')
    assert len(metrics) == 1008 and not metrics.duplicated(['seed', 'model', 'features', 'selector', 'target']).any()
    assert set(metrics.seed) == set(old_fp['seeds'][:21])
    cells = source / 'checkpoints/cells'
    verified = 0
    for record_path in cells.glob('*.json'):
        record = json.loads(record_path.read_text(encoding='utf-8'))
        prediction = record_path.with_suffix('.csv')
        assert prediction.is_file() and digest(prediction) == record['prediction_sha256']
        verified += 1
    assert verified >= len(metrics) and verified < 1440
    for row in metrics.itertuples(index=False):
        record_path = cells / Path(row.prediction_file).with_suffix('.json')
        assert record_path.is_file()
        record = json.loads(record_path.read_text(encoding='utf-8'))
        assert record['prediction_sha256'] == row.prediction_sha256

    shutil.copytree(source / 'checkpoints', target)
    provenance = {
        'reason': 'Original parent and training child exited without a terminal marker',
        'source_run_id': source.name,
        'source_manifest_sha256': digest(source / 'run_manifest.json'),
        'source_fingerprint_sha256': digest(source / 'checkpoints/fingerprint.json'),
        'completed_metric_rows_imported': len(metrics),
        'cell_prediction_hashes_verified': verified,
        'source_run_left_unchanged': True,
    }
    (target / 'RECOVERY_PROVENANCE.json').write_text(json.dumps(provenance, indent=2), encoding='utf-8')
    print(json.dumps(provenance), flush=True)
    sys.argv = [str(ORIGINAL), '--log-dir', args.log_dir, *remaining]
    runpy.run_path(str(ORIGINAL), run_name='__main__')


if __name__ == '__main__':
    main()
