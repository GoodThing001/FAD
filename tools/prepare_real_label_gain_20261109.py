"""Freeze paired internal splits and identity-only external queries before inference."""
import csv
import json
import shutil
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TAG = 'real_label_gain_20261109'


def read_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def main():
    cfg = ROOT / 'configs/experiments' / TAG
    inputs = ROOT / 'data/experiments' / TAG
    assert not cfg.exists() and not inputs.exists()
    cfg.mkdir(parents=True)
    inputs.mkdir(parents=True)
    paths = {'D0': 'data/latest_20261021/dataset.csv',
             'N': 'data/measurement_returns/v2_20261109/nonR/returned_900.csv',
             'S': 'data/measurement_returns/facs_supplement_20261109/new_unique_379.csv'}
    for name, path in paths.items():
        shutil.copyfile(ROOT / path, inputs / (name + '.csv'))
    frozen = read_rows(ROOT / 'data/latest_20261021/pending_candidates_1000_predict_gain_v2_20261031.csv')
    r = sorted([row for row in frozen if row['R_external_holdout'] == 'True'], key=lambda x: x['code'])
    with (inputs / 'R_identities.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['candidate_id', 'Sequence', 'code'])
        writer.writeheader()
        writer.writerows({key: row[key] for key in writer.fieldnames} for row in r)
    groups = {name: read_rows(inputs / (name + '.csv')) for name in paths}
    identities = [{row['candidate_id'] for row in groups[name]} for name in paths]
    assert list(map(len, identities)) == [2004, 900, 379]
    assert len(set.union(*identities)) == 3283
    assert not set.union(*identities).intersection(row['candidate_id'] for row in r)
    nonr_ids = sorted(identities[1])
    splits = []
    for seed in range(2026110901, 2026110931):
        order = np.random.Generator(np.random.PCG64(seed)).permutation(900)
        splits.append({'seed': seed, 'train_ids': sorted(nonr_ids[i] for i in order[180:]),
                       'val_ids': sorted(nonr_ids[i] for i in order[:180])})
    assert len(splits) == 30
    for name in ('scorer.json', 'source_identity.json'):
        shutil.copyfile(ROOT / 'configs/experiments/batch_information_gain_20261103' / name, cfg / name)
    limits = {'model_loads_attempted': 1, 'model_loads_completed': 1,
              'contexts_attempted': 93, 'contexts_completed': 93,
              'predicts_attempted': 93, 'predicts_returned': 93, 'predicts_completed': 93,
              'views_charged': 744, 'views_completed': 744}
    plan = {
        'tag': TAG, 'status': 'APPROVED_FROZEN_BEFORE_MODEL', 'date': '2026-11-09',
        'created_unix': time.time(), 'authorization': 'User approved 30-seed validation plus three final contexts on RTX5090.',
        'identity_root': '/home/hzeng/project/FAD_REFRESH_20261021', 'limits': limits,
        'model_process_wall_seconds': 7200, 'numeric_cutoff_seconds': 72000,
        'total_calendar_seconds': 86400, 'automatic_retry': False,
        'inputs': {**{name: f'data/experiments/{TAG}/{name}.csv' for name in paths},
                   'R': f'data/experiments/{TAG}/R_identities.csv'},
        'input_sources': paths, 'model_seed': 20261030, 'n_views': 8,
        'internal': {'seeds': 30, 'train_N': 720, 'validation_N': 180,
                     'arms': {'A': 2004, 'B': 2724, 'C': 3103},
                     'splits_depend_on': 'candidate IDs and preregistered RNG only',
                     'inference': 'Descriptive paired differences across overlapping splits; no independent-seed inferential CI.'},
        'final': {'arms': {'A': 2004, 'B': 2904, 'C': 3283}, 'query_rows': 100,
                  'all_predictions_frozen_before_R_reveal': True,
                  'bootstrap_seed': 2026103005, 'bootstrap_draws': 10000,
                  'minimum_valid_bootstrap': 9500, 'formal_contrasts': ['B-A', 'C-B'],
                  'formal_spearman_CI_level': 0.975, 'descriptive_CI_level': 0.95},
        'post_result_tuning': False, 'selection_or_measurement_after_evaluation': False,
    }
    def write(path, value):
        path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    write(cfg / 'frozen_plan.json', plan)
    write(cfg / 'shared_splits.json', splits)
    for name, args in [('predict', {}), ('cpu-tests', {'cpu-tests': True})]:
        write(cfg / (name + '.json'), {'name': TAG + '_' + name, 'dataset_id': 'fad_latest_20261021',
              'entrypoint': f'scripts/reproduction/{TAG}/entrypoint.py', 'arguments': args,
              'acceptance': {'expect_marker': 'DONE', 'expect_exit_code': 0, 'expected_rows': 1}})
    out = ROOT / 'reports' / TAG
    out.mkdir(parents=True, exist_ok=True)
    write(out / 'preparation.json', {'training_groups': {k: len(v) for k, v in groups.items()},
          'R_identity_only_rows': len(r), 'split_count': len(splits),
          'distinct_internal_validation_sequences': len(set().union(*(set(s['val_ids']) for s in splits))),
          'model_calls_added': 0, 'R_labels_read': False})
    print(json.dumps({'status': 'PREPARED', 'splits': 30, 'contexts_max': 93, 'views_max': 744}))


if __name__ == '__main__':
    main()
