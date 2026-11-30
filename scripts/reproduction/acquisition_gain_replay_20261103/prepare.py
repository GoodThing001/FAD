"""Register new paired splits and the decision rule before numerical replay."""
import math
import shutil
import time
import numpy as np
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from .common import ROOT, CFG, OUT, TAG, data, derived, read, write, validate_split
from .acquisition import visible, queries


def main():
    assert not CFG.exists() and not OUT.exists()
    CFG.mkdir(parents=True)
    OUT.mkdir(parents=True)
    frame, keys, y, digest = data()
    groups = np.array([int(k) >> 14 for k in keys])
    old = read(ROOT / 'configs/experiments/one_shot_1000_predict_gain_v2_20261031/shared_splits.json')
    previous = {tuple(sorted(s['H'])) for s in old.values()}
    splits, excluded = [], []
    predictions = 0
    for phase, first in [('group', 2026111001), ('random', 2026112001)]:
        accepted, seed = 0, first
        while accepted < 100:
            if phase == 'random':
                train, H = train_test_split(np.arange(2004), test_size=401, random_state=seed)
            else:
                train, H = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=seed).split(keys, groups=groups))
            identity = tuple(sorted(map(int, H)))
            if len(train) < 1300 or identity in previous:
                excluded.append({'seed': seed, 'phase': phase, 'train_rows': len(train), 'reason': 'infeasible_or_previously_registered_holdout'})
                seed += 1
                continue
            previous.add(identity)
            order = np.random.default_rng(derived(seed, 0)).permutation(train)
            L = sorted(map(int, order[:400]), key=lambda i: frame[i]['candidate_id'])
            U = sorted(map(int, order[400:]), key=lambda i: int(keys[i]))
            H = sorted(map(int, H), key=lambda i: int(keys[i]))
            spec = {'phase': phase, 'seed': seed, 'model_seed': derived(seed, 1), 'L': L, 'U': U, 'H': H, 'budget': 900}
            validate_split(spec)
            if phase == 'group':
                assert not set(groups[L+U]) & set(groups[H])
            query = queries(visible(frame, keys, spec))
            assert set(map(int, keys[L+U])) <= set(query)
            spec['query_keys'] = query
            spec['physical_prediction_blocks'] = math.ceil(len(query)/256)+4*math.ceil(len(H)/256)
            predictions += spec['physical_prediction_blocks']
            splits.append(spec)
            accepted += 1
            seed += 1
    plan = {'tag': TAG, 'created_unix': time.time(), 'dataset_id': 'fad_latest_20261021', 'data_sha256': digest,
            'question': 'prediction gain of delivered v2 uniform rule versus finite-pool VNS/ILS batch rule',
            'initial_labels': 400, 'new_labels_per_method': 900, 'holdout': '401 random; approximately 20 percent unseen A groups',
            'phases': {'group': 100, 'random': 100}, 'methods': ['v2_R', 'VNS', 'greedy'], 'initial_model_per_split': True,
            'primary': 'group paired post-label Spearman(VNS)-Spearman(v2_R)', 'secondary': ['random paired difference', 'learning increment versus initial model', 'MAE', 'RMSE', 'greedy control'],
            'decision': {'recommend_VNS_only_if': 'group mean > 0 and paired CI95 low > 0; random CI95 low >= -0.01', 'otherwise': 'retain delivered v2',
                         'claim_scope': 'finite observed-pool predictive gain; no new-space guarantee or full-neighborhood mechanism validation'},
            'bootstrap': {'draws': 10000, 'group_seed': 2026110301, 'random_seed': 2026110302, 'unit': 'paired outer split; overlapping historical observations limit population inference'},
            'finite_pool_adapter': {'selectable': 'U only', 'search_domain': 'L union U', 'preanchors': '32 farthest-first in best L label quartile',
                'anchor_scores': 'fresh L-only predictions of complete hypothetical N1', 'supplemental_query': 'all 32 preanchors N1/N2; sequence-only virtual keys may coincide with H, H identity/labels are never visible',
                'mechanism': 'original 36+7+7 per anchor; reveal only U intersections; all unavailable slots go to coverage',
                'search': 'original five-arm policy, eight blocks, cap 4096 and transition cap 4096',
                'nominations': 'up to 10 per arm/block; finite-pool shortages explicitly saved and go to coverage',
                'coverage': 'original maximin Hamming and A count tie rule on U, excluding L and selected M/S',
                'outside_U_labels': 'never imputed; predictions never become labels', 'real_R100': 'preserved and never read as measured outcomes'},
            'limits': {'model_loads_attempted': 1, 'contexts_attempted': 800, 'predicts_attempted': predictions, 'views_charged': 8*predictions},
            'model_process_wall_seconds': 21600, 'task_calendar_seconds': 86400, 'automatic_retry': False,
            'identity_root': '/home/hzeng/project/FAD_REFRESH_20261021', 'execution': {'max_GPU_model_processes': 1, 'CPU_threads': 1, 'GPU_limit': 'floor0.25(min(0.8*total,free-2)); minimum 2GiB'},
            'real_measurements': False, 'post_measurement_training': False, 'replace_existing_candidate_lists': False}
    write(CFG / 'frozen_plan.json', plan)
    write(CFG / 'shared_splits.json', splits)
    write(CFG / 'excluded_splits.json', excluded)
    for name in ['scorer.json', 'source_identity.json']:
        shutil.copyfile(ROOT / 'configs/experiments/rna_vns_ils_20261102' / name, CFG / name)
    for stage in ['cpu-tests', 'replay']:
        write(CFG / (stage+'.json'), {'name': TAG+'_'+stage, 'dataset_id': 'fad_latest_20261021',
              'entrypoint': 'scripts/reproduction/'+TAG+'/entrypoint.py', 'arguments': {'stage': stage},
              'acceptance': {'expect_marker': 'DONE', 'expect_exit_code': 0, 'expected_rows': 1}})
    protected = OUT / 'preserved_inputs'
    protected.mkdir()
    paths = [ROOT/'data/latest_20261021'/n for n in ['pending_candidates_1000_predict_gain_v2_20261031.csv', 'pending_candidates_1000_vns_ils_20261102.csv', 'README.md']]
    for tag in ['one_shot_1000_predict_gain_v2_20261031', 'rna_vns_ils_1000_20261102']:
        paths.extend((ROOT/'reports'/tag/'main').glob('*'))
        paths.append(ROOT/'reports'/tag/'call_ledger.json')
    mapping = {}
    for i, path in enumerate(paths):
        shutil.copyfile(path, protected/f'{i:03d}.bin')
        mapping[path.relative_to(ROOT).as_posix()] = f'{i:03d}.bin'
    write(protected/'files.json', mapping)
    write(OUT/'preparation.json', {'status': 'REGISTERED_BEFORE_MODEL_CALLS', 'splits': 200, 'limits': plan['limits'], 'heldout_labels_used_in_selection': False})
    print(plan['limits'], flush=True)


if __name__ == '__main__':
    main()
