"""Freeze paired development, confirmation and prospective batch budgets."""
import math
import shutil
import time
import numpy as np
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from .common import ROOT, CFG, OUT, TAG, data, derived, read, write, validate_split
from .acquisition import PARAMETERS


def main():
    assert not CFG.exists() and not OUT.exists()
    CFG.mkdir(parents=True); OUT.mkdir(parents=True)
    frame, keys, y, digest = data()
    groups = keys >> 14
    previous = set()
    for tag in ['one_shot_1000_predict_gain_v2_20261031', 'acquisition_gain_replay_20261103']:
        old = read(ROOT/'configs/experiments'/tag/'shared_splits.json')
        for s in old.values() if isinstance(old, dict) else old:
            previous.add(tuple(sorted(s['H'])))
    splits, exclusions = [], []
    predictions, contexts = 0, 0
    for stage, count, first in [('development', 30, 2026113101), ('confirmation', 100, 2026114101)]:
        for phase, offset in [('group', 0), ('random', 1000)]:
            accepted, seed = 0, first+offset
            while accepted < count:
                if phase == 'group':
                    train, H = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=seed).split(keys, groups=groups))
                else:
                    train, H = train_test_split(np.arange(2004), test_size=401, random_state=seed)
                identity = tuple(sorted(map(int, H)))
                if len(train) < 1300 or identity in previous:
                    exclusions.append({'stage': stage, 'phase': phase, 'seed': seed, 'reason': 'infeasible_or_previously_registered_H'})
                    seed += 1; continue
                previous.add(identity)
                order = np.random.default_rng(derived(seed, 1)).permutation(train)
                spec = {'stage': stage, 'phase': phase, 'seed': seed, 'model_seed': derived(seed, 2),
                        'L': sorted(map(int, order[:400]), key=lambda i: frame[i]['candidate_id']),
                        'U': sorted(map(int, order[400:]), key=lambda i: int(keys[i])),
                        'H': sorted(map(int, H), key=lambda i: int(keys[i])), 'budget': 900}
                validate_split(spec)
                evaluations = 5 if stage == 'development' else 4
                spec['physical_prediction_blocks_max'] = math.ceil(len(train)/256)+evaluations*math.ceil(len(H)/256)
                predictions += spec['physical_prediction_blocks_max']; contexts += evaluations
                splits.append(spec); accepted += 1; seed += 1
    authorization = read(ROOT/'evidence'/TAG/'task_authorization.json')
    final_queries_max = 2004+32768+8192+100
    predictions += math.ceil(final_queries_max/256)
    plan = {'tag': TAG, 'created_unix': authorization['authorized_unix'], 'dataset_id': 'fad_latest_20261021',
        'data_sha256': digest, 'initial_labels': 400, 'new_labels_each': 900,
        'development': {'seeds_each_phase': 30, 'methods': ['v2_R', 'IVR', 'LCMD', 'greedy'],
                        'winner': 'highest group paired mean among IVR/LCMD with group mean>0 and random mean>=-0.005; IVR first on tie; otherwise retain v2'},
        'confirmation': {'seeds_each_phase': 100, 'methods': ['v2_R', 'development_winner', 'greedy'],
                         'gate': {'group_mean_min': .005, 'group_CI95_lower_gt': 0., 'random_CI95_lower_min': -.005,
                                  'MAE_RMSE_relative_CI95_upper_max_both_phases': .01}},
        'same_budget': '900 historical labels; computation costs recorded separately',
        'representation': PARAMETERS,
        'kernel': '0.5*exp(-Hamming/3)+0.5*exp(-0.5*((prediction_i-prediction_j)/std(y_L))^2)',
        'representation_fit': '256 uniformly sampled landmarks from L union U; no H sequences or outcomes; label scale from L only',
        'IVR': 'greedy reference-average conditional variance reduction; reference=U in replay, independent Q8192 in generation',
        'LCMD': 'TP initialization with L; posterior-kernel largest SSE cluster then farthest candidate; ties by sorted code',
        'scope': 'Nyström kernel adaptation, not native TabICL posterior or NTK reproduction',
        'bootstrap': {'draws': 10000, 'unit': 'paired outer split', 'population_limit': 'resampling fixed historical data, not independent new experiments'},
        'generation': {'pool_size': 32768, 'reference_size': 8192, 'seed': 2026110391,
                       'R100': 'exact original v2 identities, excluded from selection/reference', 'training_candidates': 900,
                       'protocol_id': 'PENDING_PROTOCOL', 'only_after_confirmation_and_audit': True},
        'limits': {'model_loads_attempted': 1, 'contexts_attempted': contexts+1,
                   'predicts_attempted': predictions, 'views_charged': 8*predictions},
        'model_process_wall_seconds': 43200, 'numeric_cutoff_seconds': 64800, 'task_calendar_seconds': 86400,
        'audit_delivery_reserve_seconds': 21600, 'automatic_retry': False,
        'identity_root': '/home/hzeng/project/FAD_REFRESH_20261021',
        'execution': {'GPU_processes': 1, 'CPU_threads': 1, 'device': 'RTX5090', 'GPU_memory': 'min(80% total, free-2GiB), rounded down to .25GiB'},
        'preserve_v2': True, 'real_measurement_submission': False, 'real_label_intake': False, 'R_reveal': False}
    write(CFG/'frozen_plan.json', plan); write(CFG/'shared_splits.json', splits); write(CFG/'excluded_splits.json', exclusions)
    for name in ['scorer.json', 'source_identity.json']:
        shutil.copyfile(ROOT/'configs/experiments/acquisition_gain_replay_20261103'/name, CFG/name)
    for stage in ['cpu-tests', 'replay', 'finalize']:
        write(CFG/(stage+'.json'), {'name': TAG+'_'+stage, 'dataset_id': 'fad_latest_20261021',
              'entrypoint': 'scripts/reproduction/'+TAG+'/entrypoint.py', 'arguments': {'stage': stage},
              'acceptance': {'expect_marker': 'PARKED' if stage == 'finalize' else 'DONE',
                             'expect_exit_code': 3 if stage == 'finalize' else 0, 'expected_rows': 1}})
    protected = OUT/'preserved_inputs'; protected.mkdir()
    previous_mapping = read(ROOT/'reports/acquisition_gain_replay_20261103/preserved_inputs/files.json')
    paths = [ROOT/p for p in previous_mapping]
    paths += [ROOT/'reports/one_shot_1000_v2_handoff_20261101/adoption.json']
    paths += list((ROOT/'runs/one_shot_1000_v2_handoff_20261101/checkpoints').glob('*.json'))
    paths = sorted(set(p for p in paths if p.is_file()))
    mapping = {}
    for i, path in enumerate(paths):
        shutil.copyfile(path, protected/f'{i:03d}.bin')
        mapping[path.relative_to(ROOT).as_posix()] = f'{i:03d}.bin'
    write(protected/'files.json', mapping)
    write(OUT/'preparation.json', {'status': 'FROZEN_BEFORE_MODEL_CALLS', 'split_count': len(splits),
          'limits': plan['limits'], 'prior_holdout_identities_excluded': True, 'prior_results_used_for_tuning': False})
    print(plan['limits'])


if __name__ == '__main__': main()
