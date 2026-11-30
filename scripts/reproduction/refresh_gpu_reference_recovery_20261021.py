"""Seed a fresh GPU run from verified checkpoints after supervisor SIGKILL."""
from __future__ import annotations

import argparse
import hashlib
import json
import runpy
import shutil
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
ORIGINAL = ROOT/'scripts/reproduction/refresh_gpu_reference_20261021.py'


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument('--resume-source', required=True)
    p.add_argument('--log-dir', required=True)
    a, remaining = p.parse_known_args()
    source = (ROOT/a.resume_source).resolve()
    ck = (ROOT/a.log_dir).resolve()
    assert ROOT.resolve() in source.parents and source.parent == ROOT/'runs'
    assert ROOT.resolve() in ck.parents and ck.parent.parent == ROOT/'runs'
    assert source != ck.parent
    assert not (source/'DONE').exists()
    assert (source/'checkpoints/fingerprint.json').is_file()
    assert (source/'run_manifest.json').is_file()
    assert not ck.exists(), 'Fresh run checkpoint destination must be empty'

    old_fp = json.loads((source/'checkpoints/fingerprint.json').read_text(encoding='utf-8'))
    old_manifest = json.loads((source/'run_manifest.json').read_text(encoding='utf-8'))
    assert old_manifest['canonical_data']['registry_match']
    assert old_manifest['canonical_data']['sha256'] == old_fp['inputs']['data/latest_20261021/dataset.csv']
    for rel, expected in old_fp['inputs'].items():
        path = ROOT/rel
        assert path.is_file() and digest(path) == expected, f'Input changed: {rel}'
    for rel, expected in old_fp['sources'].items():
        path = ROOT/rel
        assert path.is_file() and digest(path) == expected, f'Source changed: {rel}'
    assert digest(ORIGINAL) == old_fp['sources']['scripts/reproduction/refresh_gpu_reference_20261021.py']

    copied = []
    for cell in (source/'checkpoints').glob('*_MLP_*.json'):
        record = json.loads(cell.read_text(encoding='utf-8'))
        prediction = cell.with_suffix('.csv')
        assert prediction.is_file() and digest(prediction) == record['prediction_sha256']
        copied.append(cell.name)
    assert len(copied) >= 50 and len(copied) < 150
    shutil.copytree(source/'checkpoints', ck)
    provenance = {
        'reason': 'Original runner and GPU child terminated externally; no traceback or terminal marker',
        'source_run_id': source.name,
        'source_manifest_sha256': digest(source/'run_manifest.json'),
        'source_fingerprint_sha256': digest(source/'checkpoints/fingerprint.json'),
        'verified_completed_cells_copied': len(copied),
        'source_run_left_unchanged': True,
    }
    (ck/'RECOVERY_PROVENANCE.json').write_text(json.dumps(provenance, indent=2), encoding='utf-8')
    print(json.dumps(provenance), flush=True)
    sys.argv = [str(ORIGINAL), '--log-dir', a.log_dir, *remaining]
    runpy.run_path(str(ORIGINAL), run_name='__main__')


if __name__ == '__main__':
    main()
