"""Exploratory GPU ablation of new-reference features on the active 149nt data."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

from scripts.reproduction.refresh_benchmark_20261021 import atomic_json, digest, load_data, metrics
from scripts.reproduction.refresh_features_20261021 import combine
from scripts.reproduction.refresh_gpu_20261021 import train
from scripts.reproduction.refresh_reference_benchmark_20261021 import additional_blocks


ROOT = Path(__file__).resolve().parents[2]
RECIPES = ('PKWEN', 'PKWENH', 'PKWENS', 'PKWEND', 'PKWENHSD')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True)
    p.add_argument('--features', required=True)
    p.add_argument('--reference', required=True)
    p.add_argument('--reference-features', required=True)
    p.add_argument('--validation', required=True)
    p.add_argument('--seeds', type=int, default=30)
    p.add_argument('--seed-start', type=int, default=21001)
    p.add_argument('--members', type=int, default=5)
    p.add_argument('--epochs', type=int, default=80)
    p.add_argument('--output', required=True)
    p.add_argument('--log-dir', required=True)
    a = p.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('GPU required; CPU fallback would change the frozen experiment')

    df, blocks, names = load_data(a)
    ref = json.loads((ROOT / a.reference).read_text(encoding='utf-8'))
    validation = json.loads((ROOT / a.validation).read_text(encoding='utf-8'))
    assert digest(ROOT / a.reference) == validation['reference_sha256']
    assert digest(ROOT / a.reference_features) == validation['feature_sha256']
    assert digest(ROOT / a.features) == validation['base_features_sha256']
    assert ref['reference_sequence'] == df.Sequence.iloc[0]
    assert len(ref['mutation_positions_1based']) == 12

    extra, extra_names = additional_blocks(df.Sequence, ref, validation['reference_partner_0based_self_if_unpaired'])
    blocks.update(extra)
    names.update(extra_names)
    f = pd.read_csv(ROOT / a.reference_features)
    assert f.Sequence.is_unique and set(f.Sequence) == set(df.Sequence)
    f = f.set_index('Sequence').loc[df.Sequence]
    assert all(c.startswith('ref_') for c in f)
    blocks['D'] = f.to_numpy(np.float32)
    names['D'] = f.columns.tolist()

    ck = ROOT / a.log_dir
    out = ROOT / a.output
    ck.mkdir(parents=True, exist_ok=True)
    source_paths = [
        'scripts/reproduction/refresh_gpu_reference_20261021.py',
        'scripts/reproduction/refresh_gpu_20261021.py',
        'scripts/reproduction/refresh_reference_benchmark_20261021.py',
        'scripts/reproduction/refresh_benchmark_20261021.py',
        'scripts/reproduction/refresh_features_20261021.py',
    ]
    input_paths = [a.data, a.features, a.reference, a.reference_features, a.validation]
    identity = {
        'inputs': {path: digest(ROOT / path) for path in input_paths},
        'sources': {path: digest(ROOT / path) for path in source_paths},
        'recipes': list(RECIPES),
        'seeds': list(range(a.seed_start, a.seed_start + a.seeds)),
        'members': a.members,
        'epochs': a.epochs,
        'gpu_visible_device': 0,
        'role': 'post hoc exploratory new-reference neural ablation; separate from frozen classical selection',
    }
    fp = ck / 'fingerprint.json'
    if fp.exists():
        assert json.loads(fp.read_text(encoding='utf-8')) == identity, 'Resume identity changed'
    else:
        atomic_json(fp, identity)
    atomic_json(ck / 'gpu_environment.json', {
        'torch': torch.__version__,
        'cuda': torch.version.cuda,
        'visible_gpu': torch.cuda.get_device_name(0),
        'visible_gpu_index': 0,
    })

    y = df.gbsa.to_numpy()
    ids = df.candidate_id.to_numpy()
    rows = []
    for seed in identity['seeds']:
        tr, te = train_test_split(np.arange(len(df)), test_size=.2, random_state=seed)
        atomic_json(ck / f'split_{seed}.json', {'train': tr.tolist(), 'test': te.tolist()})
        for recipe in RECIPES:
            tag = f'{seed}_MLP_{recipe}'
            done = ck / f'{tag}.json'
            predfile = ck / f'{tag}.csv'
            if done.exists():
                row = json.loads(done.read_text(encoding='utf-8'))
                assert digest(predfile) == row['prediction_sha256']
            else:
                X, feature_names = combine(blocks, names, recipe)
                assert np.isfinite(X).all()
                started = time.time()
                pred, ensemble_sd = train(X, y, tr, te, seed, 'MLP', a.members, a.epochs, ck)
                assert np.isfinite(pred).all() and np.isfinite(ensemble_sd).all()
                tmp = predfile.with_suffix('.csv.tmp')
                pd.DataFrame({
                    'canonical_index': te, 'candidate_id': ids[te], 'truth': y[te],
                    'prediction': pred, 'ensemble_std': ensemble_sd,
                }).to_csv(tmp, index=False)
                tmp.replace(predfile)
                row = {
                    'seed': seed, 'model': 'MLP', 'features': recipe,
                    'selector': 'all', 'target': 'raw', 'split': 'random',
                    'n_input_features': len(feature_names), 'n_train': len(tr), 'n_test': len(te),
                    'members': a.members, 'epochs': a.epochs, **metrics(y[te], pred),
                    'seconds': time.time()-started, 'prediction_file': predfile.name,
                    'prediction_sha256': digest(predfile),
                }
                atomic_json(done, row)
            rows.append(row)
            pd.DataFrame(rows).to_csv(out, index=False)
            atomic_json(ck / 'progress.json', {'rows': len(rows), 'expected_rows': len(identity['seeds'])*len(RECIPES), 'last_seed': seed})
            print(json.dumps({'seed': seed, 'recipe': recipe, 'spearman': row['spearman'], 'rows': len(rows)}), flush=True)
    assert len(rows) == a.seeds*len(RECIPES)


if __name__ == '__main__':
    main()
