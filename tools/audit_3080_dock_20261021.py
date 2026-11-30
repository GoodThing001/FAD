"""Independently verify the completed Windows 3080 dock-availability run."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'evidence/refresh_20261021/3080/runs/refresh20261021_dock'
OUT = ROOT / 'reports/dataset_refresh_20261021'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    config = json.loads((RUN/'config.json').read_text(encoding='utf-8'))
    manifest = json.loads((RUN/'run_manifest.json').read_text(encoding='utf-8'))
    fingerprint = json.loads((RUN/'checkpoints/fingerprint.json').read_text(encoding='utf-8'))
    done = json.loads((RUN/'DONE').read_text(encoding='utf-8'))
    original = json.loads((ROOT/'configs/experiments/refresh_20261021/dock.json').read_text(encoding='utf-8'))
    assert config['arguments']['data'] == original['arguments']['data']
    assert config['arguments']['features'] == original['arguments']['features']
    for k in ('seeds','seed-start'):
        assert config['arguments'][k] == original['arguments'][k]
    assert config['acceptance'] == original['acceptance']

    data_path = ROOT/config['arguments']['data']
    features_path = ROOT/config['arguments']['features']
    assert digest(data_path) == fingerprint['data'] == manifest['canonical_data']['sha256']
    assert digest(features_path) == fingerprint['features']
    assert manifest['canonical_data']['registry_match'] is True
    assert digest(ROOT/config['entrypoint']) == fingerprint['source']
    for rel, expected in manifest['source_manifest']['files'].items():
        assert digest(ROOT/rel) == expected, rel
    assert 'Windows' in manifest['environment']['platform']

    data = pd.read_csv(data_path)
    y = data.gbsa.to_numpy()
    rows = pd.read_csv(RUN/'metrics.csv')
    assert len(rows) == done['metrics_rows'] == done['expected_rows'] == 180
    assert done['acceptance_ok'] and done['return_code'] == 0
    assert not rows.duplicated(['seed','features']).any()
    assert set(rows.seed) == set(fingerprint['seeds'])
    assert set(rows.features) == {f'{base}_{arm}' for base in ['P','PKWEN'] for arm in ['gbsa_only','observed_dock','predicted_dock']}

    checked_splits = set()
    for row in rows.itertuples(index=False):
        tr, te = train_test_split(np.arange(len(data)), test_size=.2, random_state=int(row.seed))
        if row.seed not in checked_splits:
            split = json.loads((RUN/f'checkpoints/split_{row.seed}.json').read_text(encoding='utf-8'))
            assert np.array_equal(split['train'],tr) and np.array_equal(split['test'],te)
            checked_splits.add(row.seed)
        file = RUN/'checkpoints/cells'/row.prediction_file
        cell = json.loads(file.with_suffix('.json').read_text(encoding='utf-8'))
        assert digest(file) == row.prediction_sha256 == cell['prediction_sha256']
        assert cell['arm'] == row.arm and cell['features'] == row.features
        pred = pd.read_csv(file)
        idx = pred.canonical_index.to_numpy(int)
        assert len(idx) == 401 and np.array_equal(idx,te)
        t = pred.truth.to_numpy(float)
        p = pred.prediction.to_numpy(float)
        assert np.allclose(t,y[idx],rtol=0,atol=1e-12) and np.isfinite(p).all()
        k = int(np.ceil(len(t)*.1))
        metrics = {
            'spearman':float(np.corrcoef(rankdata(t),rankdata(p))[0,1]) if np.std(p) else 0.,
            'mae':float(np.abs(t-p).mean()),
            'rmse':float(np.sqrt(np.mean((t-p)**2))),
            'top10_recall':len(set(np.argsort(t)[:k]) & set(np.argsort(p)[:k]))/k,
            'best10_regret':float(np.min(t[np.argsort(p)[:10]])-np.min(t)),
        }
        for name, value in metrics.items():
            assert abs(value-getattr(row,name)) < (1e-5 if name in ('mae','rmse') else 1e-10), (row.prediction_file,name)

    audit = {'status':'PASS','run_id':RUN.name,'source_host':manifest['environment']['hostname'],
             'platform':manifest['environment']['platform'],'predictions_verified':len(rows),
             'exact_split_replays':len(checked_splits),'data_sha256':fingerprint['data'],
             'feature_sha256':fingerprint['features'],'source_files_verified':len(manifest['source_manifest']['files']),
             'metrics_recomputed':list(metrics)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/'dock_3080_prediction_audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')

    rng = np.random.default_rng(21021)
    paired = []
    for base in ('P','PKWEN'):
        baseline = rows[rows.features==base+'_gbsa_only'].set_index('seed').spearman
        for arm in ('observed_dock','predicted_dock'):
            d = rows[rows.features==base+'_'+arm].set_index('seed').spearman-baseline
            assert len(d)==30 and d.notna().all()
            bootstrap = rng.choice(d.to_numpy(),(10000,30),replace=True).mean(axis=1)
            paired.append({'features':base,'arm':arm,'mean_delta':float(d.mean()),
                           'ci95':np.quantile(bootstrap,[.025,.975]).tolist(),
                           'wins':int((d>1e-12).sum()),'ties':int((abs(d)<=1e-12).sum()),
                           'losses':int((d< -1e-12).sum()),
                           'scope':'observed docking is candidate-time availability upper bound' if arm=='observed_dock' else 'fold-clean OOF predicted docking'})
    (OUT/'dock_3080_paired_development.json').write_text(json.dumps(paired,indent=2),encoding='utf-8')
    print(json.dumps({'audit':audit,'paired':paired},indent=2))


if __name__ == '__main__':
    main()
