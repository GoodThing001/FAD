"""Audit a pulled completed reference-development run before recovery marker."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.model_selection import train_test_split


ROOT=Path(__file__).resolve().parents[1]
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('run_id',nargs='?',default='refresh20261021_reference_development')
    parser.add_argument('--allow-pending',action='store_true')
    parser.add_argument('--partial-rows',type=int,default=None)
    args=parser.parse_args()
    assert args.run_id in {'refresh20261021_reference_development','refresh20261021_reference_development_recovery1','refresh20261021_reference_confirmation'}
    run=ROOT/'evidence/refresh_20261021/runs'/args.run_id
    out=ROOT/'reports/dataset_refresh_20261021'/f'{args.run_id}_prediction_audit.json'
    assert args.allow_pending or (run/'DONE').exists()
    cfg=json.loads((run/'config.json').read_text(encoding='utf-8'))
    manifest=json.loads((run/'run_manifest.json').read_text(encoding='utf-8'))
    fp=json.loads((run/'checkpoints/fingerprint.json').read_text(encoding='utf-8'))
    assert cfg['dataset_id']=='fad_latest_20261021'
    confirmation=args.run_id=='refresh20261021_reference_confirmation'
    expected_total=400 if confirmation else 1440
    recipes_per_seed=4 if confirmation else 48
    assert cfg['acceptance']['expected_rows']==expected_total
    assert manifest['canonical_data']['registry_match']
    for rel,expected in manifest['source_manifest']['files'].items():
        assert sha(ROOT/rel)==expected,rel
    for rel,expected in fp['sources'].items():
        assert sha(ROOT/rel)==expected,rel
    config_args=cfg['arguments']
    assert sha(ROOT/config_args['data'])==fp['inputs']['data']==manifest['canonical_data']['sha256']
    assert sha(ROOT/config_args['features'])==fp['inputs']['features']
    assert sha(ROOT/config_args['reference'])==fp['inputs']['reference']
    feature_run=ROOT/'evidence/refresh_20261021/runs/refresh20261021_reference_features'
    assert sha(feature_run/'metrics.csv')==fp['inputs']['reference-features']
    assert sha(feature_run/'reference_validation.json')==fp['inputs']['validation']
    if confirmation:
        frozen=ROOT/'evidence/refresh_20261021/reports/reference_addition_20261021/frozen_recipes.json'
        assert json.loads(frozen.read_text(encoding='utf-8'))['recipes']==fp['recipes']
    data=pd.read_csv(ROOT/config_args['data'])
    y=data.gbsa.to_numpy();ids=data.candidate_id.to_numpy()
    m=pd.read_csv(run/'metrics.csv')
    expected_rows=args.partial_rows or expected_total
    assert len(m)==expected_rows and expected_rows%recipes_per_seed==0
    assert not m.duplicated(['seed','model','features','selector','target']).any()
    assert set(m.seed)==set(fp['seeds'][:expected_rows//recipes_per_seed])
    expected_recipes={tuple(r[k] for k in ('model','features','selector','target')) for r in fp['recipes']}
    assert len(expected_recipes)==recipes_per_seed
    checked=set()
    for row in m.itertuples(index=False):
        seed=int(row.seed)
        tr,te=train_test_split(np.arange(len(data)),test_size=.2,random_state=seed)
        if seed not in checked:
            split=json.loads((run/f'checkpoints/split_{seed}.json').read_text(encoding='utf-8'))
            assert np.array_equal(split['train'],tr) and np.array_equal(split['test'],te)
            checked.add(seed)
        assert (row.model,row.features,row.selector,row.target) in expected_recipes
        file=run/'checkpoints/cells'/row.prediction_file
        cell=json.loads(file.with_suffix('.json').read_text(encoding='utf-8'))
        assert sha(file)==row.prediction_sha256==cell['prediction_sha256']
        pred=pd.read_csv(file)
        idx=pred.canonical_index.to_numpy(int)
        assert len(idx)==401 and np.array_equal(idx,te)
        assert np.array_equal(pred.candidate_id.to_numpy(),ids[idx])
        t=pred.truth.to_numpy(float);p=pred.prediction.to_numpy(float)
        assert np.allclose(t,y[idx],rtol=0,atol=1e-12) and np.isfinite(p).all()
        k=int(np.ceil(len(t)*.1))
        values={'spearman':float(np.corrcoef(rankdata(t),rankdata(p))[0,1]) if np.std(p) else 0.,
                'mae':float(np.abs(t-p).mean()),'rmse':float(np.sqrt(np.mean((t-p)**2))),
                'top10_recall':len(set(np.argsort(t)[:k])&set(np.argsort(p)[:k]))/k,
                'best10_regret':float(np.min(t[np.argsort(p)[:10]])-np.min(t))}
        for key,v in values.items():
            expected=getattr(row,key)
            if abs(v-expected)<(1e-5 if key in ('spearman','mae','rmse') else 1e-10):
                continue
            if key in ('top10_recall','best10_regret'):
                budget=k if key=='top10_recall' else 10
                boundary=np.partition(p,budget-1)[budget-1]
                fixed=np.flatnonzero(p<boundary);tied=np.flatnonzero(p==boundary)
                take=budget-len(fixed)
                assert 0<take<=len(tied)
                if key=='top10_recall':
                    truth=set(np.argsort(t)[:k]);fh=len(truth&set(fixed));th=len(truth&set(tied))
                    lower=(fh+max(0,take-(len(tied)-th)))/k
                    upper=(fh+min(take,th))/k
                else:
                    base=float(np.min(t[fixed])) if len(fixed) else float('inf')
                    tied_truth=np.sort(t[tied])
                    lower=min(base,float(tied_truth[0]))-float(np.min(t))
                    upper=min(base,float(tied_truth[-take]))-float(np.min(t))
                assert lower-1e-10<=expected<=upper+1e-10,(file.name,key)
                continue
            raise AssertionError((file.name,key,v,expected))
    if args.run_id.endswith('_recovery1'):
        provenance=json.loads((run/'checkpoints/RECOVERY_PROVENANCE.json').read_text(encoding='utf-8'))
        old=ROOT/'evidence/refresh_20261021/runs'/provenance['source_run_id']
        assert sha(old/'run_manifest.json')==provenance['source_manifest_sha256']
        assert sha(old/'checkpoints/fingerprint.json')==provenance['source_fingerprint_sha256']
        assert provenance['completed_metric_rows_imported']==1008
        assert provenance['cell_prediction_hashes_verified']>=1008
        for old_file in (old/'checkpoints/cells').glob('*.json'):
            current=run/'checkpoints/cells'/old_file.name
            assert current.is_file() and sha(current)==sha(old_file)
            assert sha(current.with_suffix('.csv'))==sha(old_file.with_suffix('.csv'))
    result={'status':'PASS_PARTIAL' if args.partial_rows else 'PASS','run_id':run.name,'done_marker_present':(run/'DONE').exists(),
            'predictions_verified':len(m),'exact_split_replays':len(checked),
            'data_sha256':fp['inputs']['data'],'source_hashes_verified':len(fp['sources']),
            'metrics_recomputed':list(values)}
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
