"""Independently audit pulled new-reference neural runs and paired development scores."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / 'evidence/refresh_20261021/runs'
OUT = ROOT / 'reports/dataset_refresh_20261021'


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def audit(run_id):
    run = EVIDENCE / run_id
    assert (run / 'DONE').exists()
    config = json.loads((run / 'config.json').read_text(encoding='utf-8'))
    manifest = json.loads((run / 'run_manifest.json').read_text(encoding='utf-8'))
    fp = json.loads((run / 'checkpoints/fingerprint.json').read_text(encoding='utf-8'))
    args = config['arguments']
    df = pd.read_csv(ROOT / args['data'])
    expected = manifest['canonical_data']['sha256']
    assert sha(ROOT / args['data']).lower() == expected.lower()
    assert manifest['canonical_data']['registry_match']
    for rel, expected_source in manifest['source_manifest']['files'].items():
        assert sha(ROOT / rel) == expected_source, rel
    for rel, digest in fp['sources'].items():
        assert sha(ROOT / rel) == digest, rel
    local_inputs = {
        args['data']: ROOT / args['data'],
        args['features']: ROOT / 'evidence/refresh_20261021/runs/refresh20261021_nupack/metrics.csv',
        args['reference']: ROOT / args['reference'],
        args['reference-features']: EVIDENCE / 'refresh20261021_reference_features/metrics.csv',
        args['validation']: EVIDENCE / 'refresh20261021_reference_features/reference_validation.json',
    }
    # Base NUPACK features can be the copied active feature file; either copy is hash-bound.
    if (ROOT / args['features']).exists():
        local_inputs[args['features']] = ROOT / args['features']
    for rel, path in local_inputs.items():
        assert path.exists(), path
        assert sha(path) == fp['inputs'][rel], rel
    done = json.loads((run / 'DONE').read_text(encoding='utf-8'))
    m = pd.read_csv(run / 'metrics.csv')
    assert len(m) == done['metrics_rows'] == done['expected_rows'] == config['acceptance']['expected_rows']
    assert not m.duplicated(['seed','model','features']).any()
    assert set(m.features) == set(fp['recipes'])
    assert set(m.seed) == set(fp['seeds'])
    recovered_cells = 0
    if 'resume-source' in args:
        old = EVIDENCE / Path(args['resume-source']).name
        provenance = json.loads((run/'checkpoints/RECOVERY_PROVENANCE.json').read_text(encoding='utf-8'))
        assert provenance['source_run_id'] == old.name
        assert provenance['source_run_left_unchanged'] is True
        assert sha(old/'run_manifest.json') == provenance['source_manifest_sha256']
        assert sha(old/'checkpoints/fingerprint.json') == provenance['source_fingerprint_sha256']
        assert json.loads((old/'checkpoints/fingerprint.json').read_text(encoding='utf-8')) == fp
        for old_cell in (old/'checkpoints').glob('*_MLP_*.json'):
            copied = run/'checkpoints'/old_cell.name
            old_pred = old_cell.with_suffix('.csv')
            new_pred = copied.with_suffix('.csv')
            assert sha(old_cell) == sha(copied)
            assert sha(old_pred) == sha(new_pred)
            recovered_cells += 1
        assert recovered_cells == provenance['verified_completed_cells_copied']
    y = df.gbsa.to_numpy()
    ids = df.candidate_id.to_numpy()
    checked_splits = set()
    for row in m.itertuples(index=False):
        seed = int(row.seed)
        tr, te = train_test_split(np.arange(len(df)), test_size=.2, random_state=seed)
        if seed not in checked_splits:
            split = json.loads((run / f'checkpoints/split_{seed}.json').read_text(encoding='utf-8'))
            assert np.array_equal(split['train'], tr)
            assert np.array_equal(split['test'], te)
            checked_splits.add(seed)
        predfile = run / 'checkpoints' / row.prediction_file
        cellfile = predfile.with_suffix('.json')
        assert sha(predfile) == row.prediction_sha256
        cell = json.loads(cellfile.read_text(encoding='utf-8'))
        assert cell['prediction_sha256'] == row.prediction_sha256
        pred = pd.read_csv(predfile)
        idx = pred.canonical_index.to_numpy(int)
        assert np.array_equal(idx, te)
        assert np.array_equal(pred.candidate_id.to_numpy(), ids[idx])
        assert np.allclose(pred.truth.to_numpy(float), y[idx], rtol=0, atol=1e-12)
        p = pred.prediction.to_numpy(float)
        t = pred.truth.to_numpy(float)
        assert np.isfinite(p).all() and np.isfinite(pred.ensemble_std).all()
        s = float(np.corrcoef(rankdata(t), rankdata(p))[0, 1]) if np.std(p) else 0.
        k = max(1, int(np.ceil(len(t)*.1)))
        values = {
            'spearman': s,
            'mae': float(np.abs(t-p).mean()),
            'rmse': float(np.sqrt(np.mean((t-p)**2))),
            'top10_recall': len(set(np.argsort(t)[:k]) & set(np.argsort(p)[:k]))/k,
            'best10_regret': float(np.min(t[np.argsort(p)[:10]])-np.min(t)),
        }
        for key, value in values.items():
            reported=getattr(row,key)
            if abs(value-reported) < (1e-5 if key in ('spearman','mae','rmse') else 1e-10):
                continue
            if key in ('top10_recall','best10_regret'):
                budget=k if key=='top10_recall' else 10
                threshold=np.partition(p,budget-1)[budget-1]
                fixed=np.flatnonzero(p<threshold);tied=np.flatnonzero(p==threshold)
                take=budget-len(fixed)
                assert 0<take<=len(tied)
                if key=='top10_recall':
                    true_top=set(np.argsort(t)[:k]);fixed_hits=len(true_top&set(fixed));tied_hits=len(true_top&set(tied))
                    lower=(fixed_hits+max(0,take-(len(tied)-tied_hits)))/k
                    upper=(fixed_hits+min(take,tied_hits))/k
                else:
                    fixed_min=float(np.min(t[fixed])) if len(fixed) else float('inf')
                    tied_truth=np.sort(t[tied])
                    lower=min(fixed_min,float(tied_truth[0]))-float(np.min(t))
                    upper=min(fixed_min,float(tied_truth[-take]))-float(np.min(t))
                assert lower-1e-10<=reported<=upper+1e-10,(row.prediction_file,key)
                continue
            raise AssertionError((row.prediction_file,key,value,reported))
    result = {'status':'PASS','run_id':run_id,'data_sha256':expected,'verified_predictions':len(m),
              'exact_split_replays':len(checked_splits),'input_hashes_verified':len(local_inputs),
              'source_hashes_verified':len(fp['sources']),'recovered_cells_reverified':recovered_cells,
              'metrics_recomputed':list(values)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f'{run_id}_prediction_audit.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    return result


def development_paired(run_id):
    m = pd.read_csv(EVIDENCE / run_id / 'metrics.csv')
    base = m[m.features == 'PKWEN'].set_index('seed').spearman
    rng = np.random.default_rng(21021)
    result = []
    for key, g in m.groupby('features'):
        if key == 'PKWEN':
            continue
        d = g.set_index('seed').spearman-base
        assert len(d)==30 and d.notna().all()
        boot = rng.choice(d.to_numpy(),(10000,30),replace=True).mean(axis=1)
        ci = np.quantile(boot,[.025,.975]).tolist()
        result.append({'features':key,'baseline':'PKWEN','mean_delta':float(d.mean()),'ci95':ci,
                       'wins':int((d>1e-12).sum()),'ties':int((abs(d)<=1e-12).sum()),
                       'losses':int((d< -1e-12).sum()),
                       'eligible_for_100seed_confirmation':bool(d.mean()>=.005 and ci[0]>0 and (d>1e-12).mean()>=.6)})
    (OUT / f'{run_id}_paired_development.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    return result


if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('run_id');a=p.parse_args()
    print(json.dumps(audit(a.run_id),indent=2))
    if a.run_id in {'refresh20261021_gpu_reference_development',
                    'refresh20261021_gpu_reference_recovery1'}:
        print(json.dumps(development_paired(a.run_id),indent=2))
