"""Freeze the group5 evidence index: hashes, environment and call accounting."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas
import scipy
import sklearn

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'evidence/group5_20261123'
FILES = [
    'data/measurement_returns/group5_20261123/README.md',
    'data/measurement_returns/group5_20261123/audit.json',
    'data/measurement_returns/group5_20261123/manifest.json',
    'data/measurement_returns/group5_20261123/measurement_records_2361.csv',
    'data/measurement_returns/group5_20261123/new_unique_2361.csv',
    'data/measurement_returns/group5_20261123/source/group5-gbsa.xlsx',
    'data/measurement_returns/group5_20261123/source_digests.json',
    'data/prepared/fad_5265_d0n_g5_20261123/README.md',
    'data/prepared/fad_5265_d0n_g5_20261123/dataset.csv',
    'data/prepared/fad_5265_d0n_g5_20261123/manifest.json',
    'data/registry.csv',
    'data/dataset_catalog.csv',
    'data/README.md',
    'data/current_research_state.json',
    'reports/group5_addition_20261123/split_coverage.csv',
    'reports/group5_addition_20261123/split_summary.json',
    'reports/group5_addition_20261123/fragment_space.json',
    'reports/group5_addition_20261123/summary.json',
    'reports/group5_proxy_gain_20261123/proxy_metrics.csv',
    'reports/group5_proxy_gain_20261123/proxy_strata.csv',
    'reports/group5_proxy_gain_20261123/summary.json',
    'reports/group5_proxy_selective_20261123/selective_metrics.csv',
    'reports/group5_proxy_selective_20261123/summary.json',
    'tools/organize_group5_return_20261123.py',
    'tools/register_group5_20261123.py',
    'tools/diagnose_group5_coverage_20261123.py',
    'tools/proxy_group5_gain_20261123.py',
    'tools/proxy_group5_selective_20261123.py',
    'docs/汇报/group5新增数据接收与新增收益评估_20261123.md',
    'docs/项目记录/02_数据与参考/group5返回批次接收记录_20261123.md',
]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest().upper()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    artifacts = {}
    for name in FILES:
        path = ROOT / name
        assert path.is_file(), name
        artifacts[name] = dict(sha256=digest(path), bytes=path.stat().st_size)
    index = dict(
        tag='group5_20261123', date='2026-11-23',
        status='INGESTED_AND_DIAGNOSED_NO_MODEL_CALL',
        source=dict(file='group5-gbsa.xlsx',
                    sha256=artifacts['data/measurement_returns/group5_20261123/source/group5-gbsa.xlsx']['sha256'],
                    bytes=artifacts['data/measurement_returns/group5_20261123/source/group5-gbsa.xlsx']['bytes']),
        artifacts=artifacts,
        calls=dict(model_fits_added=0, model_predictions_added=0, gpu_seconds=0,
                   real_measurements_added=0, candidates_generated=0),
        boundaries=dict(active_pointer_changed=False, training_performed=False,
                        formal_comparison_run=False, R_labels_read=False,
                        remote_server_touched=False),
        environment=dict(python=sys.version.split()[0], numpy=np.__version__,
                         pandas=pandas.__version__, scipy=scipy.__version__,
                         sklearn=sklearn.__version__, platform=sys.platform),
        reproducibility='python tools/organize_group5_return_20261123.py; '
                        'python tools/diagnose_group5_coverage_20261123.py; '
                        'python tools/proxy_group5_gain_20261123.py; '
                        'python tools/proxy_group5_selective_20261123.py')
    path = OUT / 'index.json'
    path.write_text(json.dumps(index, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps(dict(files=len(artifacts), index_sha256=digest(path),
                          source_sha256=index['source']['sha256']), ensure_ascii=False))


if __name__ == '__main__':
    main()
