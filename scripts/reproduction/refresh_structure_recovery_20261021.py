"""Continue the frozen structure benchmark in a fresh run from audited cells."""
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
ORIGINAL = ROOT/'scripts/reproduction/refresh_benchmark_20261021.py'


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument('--resume-source',required=True)
    parser.add_argument('--log-dir',required=True)
    args,remaining=parser.parse_known_args()
    source=(ROOT/args.resume_source).resolve()
    target=(ROOT/args.log_dir).resolve()
    assert source.parent==ROOT/'runs' and target.parent.parent==ROOT/'runs'
    assert source!=target.parent and not target.exists()
    assert not (source/'DONE').exists() and not (source/'FAILED').exists()
    manifest=json.loads((source/'run_manifest.json').read_text(encoding='utf-8'))
    fp=json.loads((source/'checkpoints/fingerprint.json').read_text(encoding='utf-8'))
    config=json.loads((source/'config.json').read_text(encoding='utf-8'))
    assert manifest['canonical_data']['registry_match']
    assert manifest['canonical_data']['sha256']==fp['data_sha256']
    assert digest(ROOT/config['arguments']['data'])==fp['data_sha256']
    assert digest(ROOT/config['arguments']['features'])==fp['features_sha256']
    assert digest(ORIGINAL)==fp['source_sha256']
    assert digest(ROOT/'scripts/reproduction/refresh_features_20261021.py')==fp['feature_source_sha256']
    assert fp['phase']=='structure' and len(fp['recipes'])==128 and len(fp['seeds'])==30
    metrics=pd.read_csv(source/'metrics.csv')
    assert len(metrics)==640 and not metrics.duplicated(['seed','split','model','features','selector','target']).any()
    assert set(metrics.seed)==set(fp['seeds'][:5])
    cells=source/'checkpoints/cells'
    verified=0
    for record_path in cells.glob('*.json'):
        record=json.loads(record_path.read_text(encoding='utf-8'))
        prediction=record_path.with_suffix('.csv')
        assert prediction.is_file() and digest(prediction)==record['prediction_sha256']
        verified+=1
    assert verified>=len(metrics) and verified<3840
    for row in metrics.itertuples(index=False):
        record_path=cells/Path(row.prediction_file).with_suffix('.json')
        assert record_path.is_file()
        record=json.loads(record_path.read_text(encoding='utf-8'))
        assert record['prediction_sha256']==row.prediction_sha256

    shutil.copytree(source/'checkpoints',target)
    provenance={
        'reason':'Original supervisor and orphan training child exited before completing structure phase',
        'source_run_id':source.name,
        'source_manifest_sha256':digest(source/'run_manifest.json'),
        'source_fingerprint_sha256':digest(source/'checkpoints/fingerprint.json'),
        'completed_metric_rows_imported':len(metrics),
        'cell_prediction_hashes_verified':verified,
        'source_run_left_unchanged':True,
        'worker_change':'4 to 2; model, seeds, recipes and training-fold logic unchanged',
    }
    (target/'RECOVERY_PROVENANCE.json').write_text(json.dumps(provenance,indent=2),encoding='utf-8')
    print(json.dumps(provenance),flush=True)
    sys.argv=[str(ORIGINAL),'--log-dir',args.log_dir,*remaining]
    runpy.run_path(str(ORIGINAL),run_name='__main__')


if __name__=='__main__':
    main()
