"""Independently verify the completed Windows serial selection experiment."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'evidence/refresh_20261021/3080/runs/refresh20261021_selection_3080_serial'
OUT = ROOT / 'reports/dataset_refresh_20261021/selection_3080_prediction_audit.json'
KEY = ['seed','split','model','features','selector','target']


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_metric(name: str, value: float, expected: float, truth: np.ndarray,
                 prediction: np.ndarray, top_k: int, filename: str) -> None:
    if name == 'spearman' and np.isnan(expected):
        # Some rank-target SVR fits serialize one constant prediction value.
        # Spearman is undefined for those cells; preserve the original NaN
        # and report their count rather than silently averaging 15/30 seeds.
        assert np.unique(prediction).size == 1, filename
        return
    if abs(value - expected) <= (1e-5 if name in ('spearman','mae','rmse') else 1e-10):
        return
    if name not in ('top10_recall','best10_regret'):
        raise AssertionError((filename,name,value,expected))
    budget = top_k if name == 'top10_recall' else 10
    threshold = np.partition(prediction,budget-1)[budget-1]
    fixed = np.flatnonzero(prediction < threshold)
    tied = np.flatnonzero(prediction == threshold)
    take = budget - len(fixed)
    assert 0 < take <= len(tied)
    if name == 'top10_recall':
        true_top = set(np.argsort(truth)[:top_k])
        fh, th = len(true_top & set(fixed)), len(true_top & set(tied))
        lower = (fh + max(0,take-(len(tied)-th))) / top_k
        upper = (fh + min(take,th)) / top_k
    else:
        fixed_min = float(np.min(truth[fixed])) if len(fixed) else float('inf')
        tied_truth = np.sort(truth[tied])
        lower = min(fixed_min,float(tied_truth[0])) - float(np.min(truth))
        upper = min(fixed_min,float(tied_truth[-take])) - float(np.min(truth))
    assert lower - 1e-10 <= expected <= upper + 1e-10, (filename,name)


def main() -> None:
    cfg = json.loads((RUN/'config.json').read_text(encoding='utf-8'))
    source_cfg = json.loads((ROOT/'configs/experiments/refresh_3080_20261021/selection_serial.json').read_text(encoding='utf-8'))
    original_cfg = json.loads((ROOT/'configs/experiments/refresh_20261021/selection.json').read_text(encoding='utf-8'))
    assert cfg['name'] == source_cfg['name']
    assert cfg['dataset_id'] == source_cfg['dataset_id'] == 'fad_latest_20261021'
    assert cfg['entrypoint'] == source_cfg['entrypoint']
    assert cfg['acceptance'] == source_cfg['acceptance']
    for key,value in source_cfg['arguments'].items():
        assert cfg['arguments'][key] == value,key
    assert cfg['arguments']['workers'] == 1
    assert original_cfg['arguments']['workers'] == 4
    assert original_cfg['entrypoint'] == cfg['entrypoint']
    assert original_cfg['acceptance'] == cfg['acceptance']
    for key,value in original_cfg['arguments'].items():
        if key != 'workers':
            assert cfg['arguments'][key] == value,key
    manifest = json.loads((RUN/'run_manifest.json').read_text(encoding='utf-8'))
    fp = json.loads((RUN/'checkpoints/fingerprint.json').read_text(encoding='utf-8'))
    done = json.loads((RUN/'DONE').read_text(encoding='utf-8'))
    assert manifest['run_id'] == RUN.name and manifest['canonical_data']['registry_match']
    assert 'Windows' in manifest['environment']['platform']
    assert done['acceptance_ok'] and done['return_code'] == 0
    data_path = ROOT/cfg['arguments']['data']
    features_path = ROOT/cfg['arguments']['features']
    assert digest(data_path) == fp['data_sha256'] == manifest['canonical_data']['sha256']
    assert digest(features_path) == fp['features_sha256']
    assert digest(ROOT/cfg['entrypoint']) == fp['source_sha256']
    assert digest(ROOT/'scripts/reproduction/refresh_features_20261021.py') == fp['feature_source_sha256']
    for rel,expected in manifest['source_manifest']['files'].items():
        assert digest(ROOT/rel) == expected,rel

    data = pd.read_csv(data_path)
    target = data.gbsa.to_numpy()
    ids = data.candidate_id.to_numpy()
    rows = pd.read_csv(RUN/'metrics.csv')
    assert len(rows) == done['metrics_rows'] == done['expected_rows'] == 1080
    assert not rows.duplicated(KEY).any()
    assert set(rows.seed) == set(fp['seeds']) == set(range(21001,21031))
    expected_recipes = {tuple(r[k] for k in ('model','features','selector','target')) for r in fp['recipes']}
    assert len(expected_recipes) == 36
    splits = set()
    undefined_spearman = 0
    for row in rows.itertuples(index=False):
        recipe = (row.model,row.features,row.selector,row.target)
        assert recipe in expected_recipes and row.split == 'random'
        train,test = train_test_split(np.arange(len(data)),test_size=.2,random_state=int(row.seed))
        if row.seed not in splits:
            saved = json.loads((RUN/f'checkpoints/split_{row.seed}.json').read_text(encoding='utf-8'))
            assert saved['split'] == 'random'
            assert np.array_equal(saved['train'],train) and np.array_equal(saved['test'],test)
            splits.add(row.seed)
        predfile = RUN/'checkpoints/cells'/row.prediction_file
        cell = json.loads(predfile.with_suffix('.json').read_text(encoding='utf-8'))
        assert digest(predfile) == row.prediction_sha256 == cell['prediction_sha256']
        for key in KEY+['n_train','n_test','prediction_sha256']:
            assert cell[key] == getattr(row,key),(row.prediction_file,key)
        pred = pd.read_csv(predfile)
        idx = pred.canonical_index.to_numpy(int)
        assert len(idx) == 401 and np.array_equal(idx,test)
        assert np.array_equal(pred.candidate_id.to_numpy(),ids[idx])
        truth = pred.truth.to_numpy(float)
        prediction = pred.prediction.to_numpy(float)
        assert np.allclose(truth,target[idx],rtol=0,atol=1e-12) and np.isfinite(prediction).all()
        top_k = int(np.ceil(len(truth)*.1))
        metrics = {
            'spearman': float(np.corrcoef(rankdata(truth),rankdata(prediction))[0,1]) if np.std(prediction) else 0.,
            'mae': float(np.abs(truth-prediction).mean()),
            'rmse': float(np.sqrt(np.mean((truth-prediction)**2))),
            'top10_recall': len(set(np.argsort(truth)[:top_k]) & set(np.argsort(prediction)[:top_k]))/top_k,
            'best10_regret': float(np.min(truth[np.argsort(prediction)[:10]])-np.min(truth)),
        }
        for key,value in metrics.items():
            check_metric(key,value,getattr(row,key),truth,prediction,top_k,row.prediction_file)
        undefined_spearman += int(np.isnan(row.spearman))
    result = {'status':'PASS_WITH_UNDEFINED_SPEARMAN' if undefined_spearman else 'PASS',
              'undefined_spearman_cells':undefined_spearman,
              'undefined_policy':'Original NaN retained; exclude or explicitly score constant predictors as zero in downstream ranking',
              'run_id':RUN.name,'source_host':manifest['environment']['hostname'],
              'platform':manifest['environment']['platform'],'predictions_verified':len(rows),
              'exact_split_replays':len(splits),'data_sha256':fp['data_sha256'],
              'feature_sha256':fp['features_sha256'],'source_files_verified':len(manifest['source_manifest']['files']),
              'metrics_recomputed':list(metrics)}
    OUT.parent.mkdir(parents=True,exist_ok=True)
    OUT.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    main()
