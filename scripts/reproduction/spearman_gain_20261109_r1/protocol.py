"""Input identity, exact partitions, and the registered comparisons."""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import time

import numpy as np
from scipy.stats import rankdata, pearsonr
from sklearn.model_selection import train_test_split, KFold

from scripts.reproduction.real_label_gain_20261109.common import (
    POSITIONS, codes, features, read, rows, table, validate_groups, write,
)

ROOT = Path(__file__).resolve().parents[3]
TAG = 'spearman_gain_20261109_r1'
CFG = ROOT / 'configs/experiments' / TAG
OUT = ROOT / 'reports' / TAG
EVIDENCE = ROOT / 'evidence' / TAG
SOURCE = 'data/experiments/real_label_gain_20261109'
INPUTS = {
    'D0': 'data/latest_20261021/dataset.csv',
    'N': SOURCE + '/N.csv',
    'S': 'data/measurement_returns/facs_supplement_20261109/new_unique_379.csv',
    'R': SOURCE + '/R_identities.csv',
}
TASKS = ('OLD', 'NEW', 'A_GROUP')
FEATURES = {
    'FEAT_GG': 'pair118_135_GG',
    'FEAT_REF': 'ref_target_probability',
    'FEAT_U68': 'nupack_unpaired_68',
    'FEAT_D94': 'nupack_pair_distance_94',
    'FEAT_TRI': 'TRI_118_136_138',
}
CANDIDATES = ('P_B', 'F_B', 'T_C', 'SUP', *FEATURES)
ALPHAS = (0., .25, .5, 1.)
FINAL_SEED = 20261030
LIMITS = {'contexts_attempted': 4000, 'predicts_attempted': 4100, 'views_charged': 32800}
PHASE_LIMITS = {'preflight': (24, 72), 'review': (12, 24)}
IDENTITY = Path('/home/hzeng/project/FAD_REFRESH_20261021')
NUPACK = '/home/hzeng/envs/nupack_env_py39/bin/python'
PFN = '/home/hzeng/envs/tabpfn35_native_20261028/bin/python'
OLD_TAG = 'rna_round16_columns_3080_recovery1_20261028'
REFERENCE_FOLD = 'evidence/refresh_20261021/runs/refresh20261021_reference_features/reference_validation.json'
CACHE = 'reports/rna_feature_adaptation_round16_20261027/features_canonical.npz'


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024**2), b''):
            value.update(block)
    return value.hexdigest()


def inputs(verify_sources=False):
    records = {name: rows(ROOT / path) for name, path in INPUTS.items()}
    reference = read(ROOT / 'data/latest_20261021/reference.json')
    assert tuple(reference['mutation_positions_1based']) == POSITIONS
    validate_groups(records, reference['reference_sequence'])
    pointer = read(ROOT / 'data/active_dataset.json')
    registry = [r for r in rows(ROOT / 'data/registry.csv') if r['dataset_id'] == pointer['dataset_id']]
    assert pointer['dataset_id'] == 'fad_latest_20261021' and pointer['path'] == INPUTS['D0']
    assert len(registry) == 1
    actual = {name: digest(ROOT / path) for name, path in INPUTS.items()}
    assert actual['D0'].lower() == pointer['sha256'].lower() == registry[0]['sha256'].lower()
    if verify_sources:
        assert records['N'] == rows(ROOT / 'data/measurement_returns/v2_20261109/nonR/returned_900.csv')
        assert records['S'] == rows(ROOT / (SOURCE + '/S.csv'))
        assert records['D0'] == rows(ROOT / (SOURCE + '/D0.csv'))
        for prepared, names in [('fad_2904_v2_20261109', ('D0','N')),
                                ('fad_3283_v2_facs_20261109', ('D0','N','S'))]:
            combined = rows(ROOT / 'data/prepared' / prepared / 'dataset.csv')
            expected = [r for name in names for r in records[name]]
            assert len(combined) == len(expected)
            assert {(r['Sequence'], float(r['gbsa'])) for r in combined} == {
                (r['Sequence'], float(r['gbsa'])) for r in expected}
    for name in ('N', 'S'):
        records[name].sort(key=lambda r: r['candidate_id'])
    frame = [dict(r, source=name) for name in ('D0','N','S') for r in records[name]]
    return records, frame, reference, actual


def inner_splits(d0, base):
    seed = int(np.random.SeedSequence([base, 20261109]).generate_state(1, dtype=np.uint32)[0])
    d0 = np.asarray(d0)
    return [dict(train=d0[tr].tolist(), test=d0[te].tolist(),
                 seed=int(np.random.SeedSequence([base,20261109,fold+1]).generate_state(1,dtype=np.uint32)[0]))
            for fold,(tr,te) in enumerate(KFold(3, shuffle=True, random_state=seed).split(d0))]


def split(task, seed, sources, groups, *, inner=True):
    d, n, s = [np.flatnonzero(sources == name) for name in ('D0','N','S')]
    held = []
    if task in ('bridge', 'OLD'):
        d, te = train_test_split(d, test_size=.2, random_state=seed)
        if task == 'OLD':
            d.sort()
    elif task == 'NEW':
        n, te = train_test_split(n, test_size=.2, random_state=seed)
        n.sort()
    elif task == 'A_GROUP':
        labels = np.unique(groups[n])
        held = sorted(np.random.default_rng(seed).choice(labels, math.ceil(.2*len(labels)), replace=False).tolist())
        te = n[np.isin(groups[n], held)]
        d,n,s = [x[~np.isin(groups[x], held)] for x in (d,n,s)]
    else:
        raise ValueError(task)
    result = dict(task=task, seed=seed, D0=d.tolist(), N=n.tolist(), S=s.tolist(), test=te.tolist(), test_A=held)
    if inner:
        result['inner'] = inner_splits(d, seed)
    validate_split(result, sources, groups)
    return result


def validate_split(spec, sources, groups):
    te = spec['test']
    tr = spec['D0'] + spec['N'] + spec['S']
    assert len(set(tr)) == len(tr) and len(set(te)) == len(te) and not set(tr)&set(te)
    assert all(sources[i] == name for name in ('D0','N','S') for i in spec[name])
    assert set(sources[te]) == ({'D0'} if spec['task'] in ('OLD','bridge') else {'N'})
    if spec['task'] == 'A_GROUP':
        assert set(groups[te]) == set(spec['test_A']) and not set(groups[tr]) & set(groups[te])
        assert set(te) == set(np.flatnonzero((sources=='N') & np.isin(groups, spec['test_A'])))
    for fold in spec.get('inner', []):
        assert not set(fold['train']) & set(fold['test'])
        assert set(fold['train'] + fold['test']) == set(spec['D0'])
        assert not set(fold['train'] + fold['test']) & set(te)


def spearman(y, p):
    if not np.isfinite(p).all() or not np.isfinite(y).all():
        raise ValueError('nonfinite_prediction_or_truth')
    if len(y) < 2 or np.ptp(y) == 0 or np.ptp(p) == 0:
        return None
    return float(pearsonr(rankdata(y), rankdata(p)).statistic)


def metrics(y, p, ids):
    k = math.ceil(len(y)/10)
    actual, pred = (np.lexsort((ids, v)) for v in (y,p))
    return dict(spearman=spearman(y,p),
                MAE=float(np.abs(y-p).mean()), RMSE=float(np.sqrt(np.mean((y-p)**2))),
                top10_recall=len(set(actual[:k]) & set(pred[:k]))/k,
                best10_regret=float(y[pred[:10]].min()-y.min()),
                undefined_reason=('constant_truth' if np.ptp(y)==0 else
                                  'constant_prediction' if np.ptp(p)==0 else None))


def mix(left, right, weight):
    ids, a = left
    other, b = right
    assert np.array_equal(ids,other) and a.shape == b.shape
    assert np.isfinite(a).all() and np.isfinite(b).all()
    return (1-weight)*a.astype(np.float64) + weight*b.astype(np.float64)


def select_alpha(folds):
    scores = [[spearman(y,mix((ids,b),(ids,c),alpha)) for y,ids,b,c in folds] for alpha in ALPHAS]
    assert len(folds) == 3 and all(v is not None for row in scores for v in row)
    means = np.mean(scores, axis=1)
    index = int(np.flatnonzero(means >= max(means)-1e-12)[0])
    return dict(alphas=list(ALPHAS), fold_spearman=scores, means=means.tolist(), alpha=ALPHAS[index])


def paired(a, b, index, tail):
    assert len(a) == len(b) == index.shape[1]
    if any(x is None for x in list(a)+list(b)):
        return dict(n=len(a),mean=None,median=None,wins=None,ties=None,losses=None,low=None,high=None,
                    interval='split_randomness_CI',reason='undefined_seed')
    delta = np.asarray(a)-np.asarray(b)
    lo,hi = np.quantile(delta[index].mean(axis=1), [tail,1-tail])
    return dict(n=len(delta),mean=float(delta.mean()),median=float(np.median(delta)),
                wins=int((delta>1e-12).sum()),ties=int((abs(delta)<=1e-12).sum()),losses=int((delta<-1e-12).sum()),
                low=float(lo),high=float(hi),interval='split_randomness_CI',tail=tail,reason=None)


def prepare():
    records, frame, reference, identities = inputs(True)
    old = read(ROOT/'reports'/OLD_TAG/'shared_splits.json')
    old = {int(v['seed']):v for v in old.values()}
    history = read(EVIDENCE/'historical_bridge_metrics.json')
    old_metrics = {int(r['seed']):float(r['spearman']) for r in history['metrics']}
    ranges = {'development': [31109001,31209001,31309001], 'confirmation': [32109001,32209001,32309001]}
    sources = np.asarray([r['source'] for r in frame])
    a = np.asarray([r['Sequence'][114:119] for r in frame])
    bridge = [split('bridge',i,sources,a,inner=False) for i in range(171001,171031)]
    for item in bridge:
        assert item['D0'] == old[item['seed']]['train'] and item['test'] == old[item['seed']]['test']
        assert item['seed'] in old_metrics
    partitions = {'bridge':bridge}
    for stage, starts in ranges.items():
        n = 30 if stage=='development' else 100
        partitions[stage] = {task:[split(task,i,sources,a) for i in range(start,start+n)]
                             for task,start in zip(TASKS,starts)}
    partitions['final'] = dict(D0=list(range(2004)),N=list(range(2004,2904)),S=list(range(2904,3283)),
                               seed=FINAL_SEED, inner=inner_splits(range(2004),FINAL_SEED))
    assert max(len(f['test']) for s in partitions['development']['OLD'] for f in s['inner']) == 535
    assert max(len(f['test']) for f in partitions['final']['inner']) == 668
    assert len({x['seed'] for stage in ('development','confirmation') for task in TASKS
                for x in partitions[stage][task]})==390
    old_model = read(ROOT/'configs/experiments'/OLD_TAG/'plan.json')
    icl = read(ROOT/'configs/experiments/real_label_gain_20261109/scorer.json')['TabICL']
    assert all(old_model[k]==icl[k] for k in ('source_path','source_commit','weight_path','inference_kwargs'))
    pfn = read(ROOT/'configs/experiments/tabpfn35_native_recovery2_20261028/frozen_plan.json')['TabPFN']
    started = time.time()
    plan = dict(task=TAG,dataset_id='fad_latest_20261021',inputs=INPUTS,input_sha256=identities,
                sources={k:len(v) for k,v in records.items()},reference=reference, positions=list(POSITIONS),
                protocol_id='FAD_D0_MMGBSA_COMPATIBLE_20261109',old_bridge_spearman=old_metrics,
                TabICL=icl,TabPFN=pfn,identity_root=IDENTITY.as_posix(),features=FEATURES,candidates=list(CANDIDATES),
                final_seed=FINAL_SEED,alpha_grid=list(ALPHAS),split_seed_ranges=ranges,limits=LIMITS,
                finalization_model_seconds=48*3600,started_unix=started,deadline_unix=started+7*86400,
                bootstrap_draws=20000,development_statistical_seed=2026110999,
                confirmation_statistical_seed=2026111000,descriptive_draws=2000,
                descriptive_statistical_seed=2026111001,development_tail=.05/18,
                confirmation_tail=.025,min_old_delta=.005,protect_delta=-.01,
                gpu_processes=1,gpu_allocator_GiB=25,blas_threads=1,nupack_workers=4,
                max_workers=7,training_order='D0 original within split, then N and S by candidate_id',
                full_batch_queries=True, R_labels_read=False,
                h0_policy='recompute on the pinned 5090 environment; compare all 30 saved Spearman values',
                warm_cache_d0_source=CACHE,reference_fold_source=REFERENCE_FOLD,
                historical_bridge_source=history['source']+'#'+history['member'])
    for path in (CFG/'protocol.json',CFG/'shared_splits.json',CFG/'execute.json'):
        assert not path.exists(),path
    write(CFG/'protocol.json',plan)
    write(CFG/'shared_splits.json',partitions)
    table(CFG/'row_identity.csv',[dict(index=i,candidate_id=r['candidate_id'],source=r['source'],Sequence=r['Sequence'])
                                  for i,r in enumerate(frame)])
    write(CFG/'execute.json',dict(name=TAG,dataset_id=plan['dataset_id'],
          entrypoint=f'scripts/reproduction/{TAG}/entrypoint.py',arguments={'data':INPUTS['D0']},
          acceptance=dict(expect_marker='DONE',expect_exit_code=0,expected_rows=1)))
    write(EVIDENCE/'input_admission.json',dict(status='PASS',inputs=INPUTS,sha256=identities,
          counts=plan['sources'],old_splits_exact=30,reference_scaffold_verified=True,
          prepared_tables_match=True,R_truth_accessed=False))


if __name__=='__main__':
    prepare()
