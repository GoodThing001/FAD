"""Direct saved-record audit, independent of acquisition and metric validators."""
from collections import Counter
import math
import random
import time
import numpy as np
from scipy.stats import rankdata, pearsonr
from .common import ROOT, CFG, OUT, data, read, rows, code_array


def mutations(key, radius=1):
    from itertools import combinations, product
    word = code_array([key])[0]
    for sites in combinations(range(12), radius):
        for changes in product(*[[b for b in range(4) if b != word[s]] for s in sites]):
            changed = word.copy()
            changed[list(sites)] = changes
            yield int(changed.astype(np.uint32) @ (4**np.arange(11, -1, -1, dtype=np.uint32)))


def audit():
    cpu, wall = time.process_time(), time.time()
    frame, keys, y, digest = data()
    ids = np.array([r['candidate_id'] for r in frame])
    specs = read(CFG/'shared_splits.json')
    records = {(r['phase'], int(r['seed']), r['method']): r for r in rows(OUT/'metrics.csv')}
    all_keys = set(map(int, keys))
    assert len(specs) == 200 and len(records) == 800
    checked_blocks, observed_queries, totals = 0, 0, Counter()
    phase_differences = {'group': [], 'random': []}
    for spec in specs:
        folder = OUT/spec['phase']/str(spec['seed'])
        L, U, H = [set(spec[k]) for k in ['L', 'U', 'H']]
        assert len(L) == 400 and len(U) >= 900 and not (L & U or L & H or U & H) and L | U | H == set(range(2004))
        if spec['phase'] == 'group':
            assert not {int(keys[i]) >> 14 for i in L | U} & {int(keys[i]) >> 14 for i in H}
        with np.load(folder/'initial_context/inputs.npz') as inputs:
            assert inputs['candidate_id'].tolist() == ids[spec['L']].tolist()
            assert np.array_equal(inputs['codes'], code_array(keys[spec['L']])) and np.array_equal(inputs['labels'], y[spec['L']])
        with np.load(folder/'initial_context/statistics.npz') as saved:
            labels = y[spec['L']].astype(np.float32).astype(np.float64)
            assert np.allclose(saved['mean'], labels.mean(), atol=1e-12, rtol=1e-12)
            assert np.allclose(saved['scale'], labels.std(), atol=1e-12, rtol=1e-12)
        prediction = {}
        for block in sorted((folder/'initial_context/acquisition_queries').glob('*.npz')):
            with np.load(block) as saved:
                assert saved['raw_views'].shape == (8, len(saved['prediction']))
                assert np.allclose(saved['raw_views'].mean(0), saved['prediction'], atol=1e-5, rtol=1e-5)
                numbers = saved['codes'].astype(np.uint32) @ (4**np.arange(11, -1, -1, dtype=np.uint32))
                prediction.update(zip(map(int, numbers), map(float, saved['prediction'])))
                checked_blocks += 1
        assert sorted(prediction) == spec['query_keys']
        known, pool = {int(keys[i]) for i in L}, {int(keys[i]) for i in U}
        commitment, selection = read(folder/'committed_batches.json'), read(folder/'selection.json')
        reveal = read(folder/'oracle_reveal.json')
        assert commitment['committed_unix'] <= reveal['reveal_unix']
        assert commitment['U_labels_revealed'] is False and commitment['H_labels_revealed'] is False
        for method, selected in commitment['methods'].items():
            assert len(selected) == len(set(selected)) == 900 and set(selected) <= U
            assert commitment['candidate_ids'][method] == ids[selected].tolist()
            assert reveal['selected_indices'][method] == selected and reveal['selected_labels'][method] == y[selected].tolist()
        seed = int(np.random.SeedSequence([20261103, spec['seed'], 410]).generate_state(1)[0])
        assert [int(keys[i]) for i in commitment['methods']['v2_R']] == np.random.default_rng(seed).choice(sorted(pool), 900, replace=False).tolist()
        assert [int(keys[i]) for i in commitment['methods']['greedy']] == sorted(pool, key=lambda k: (prediction[k], k))[:900]
        anchors = selection['anchors']
        assert len(anchors) == len(set(anchors)) == 8 and set(anchors) <= known
        assert len(selection['relations']) == 400
        for block, parent in enumerate(anchors):
            group = [r for r in selection['relations'] if r['block'] == block]
            assert Counter(r['role'] for r in group) == {'single': 36, 'directed_double': 7, 'random_double': 7}
            assert {r['key'] for r in group if r['role'] == 'single'} == set(mutations(parent))
            for row in group:
                value = row['key']
                distance = int(np.count_nonzero(code_array([parent])[0] != code_array([value])[0]))
                assert distance == (1 if row['role'] == 'single' else 2)
                assert row['availability'] == ('L' if value in known else 'U' if value in pool else 'UNLABELABLE')
        M = {r['key'] for r in selection['relations']} & pool
        S = set()
        for arm in ['G', 'R0', 'D0', 'R1', 'D1']:
            previous = set()
            for block in range(8):
                path = folder/'search'/f'block_{block}'/arm
                with np.load(path/'queries.npz') as q:
                    values = list(map(int, q['key']))
                    assert len(values) == len(set(values)) <= 4096 and set(values) <= known | pool
                    assert all(float(v) == prediction[k] for k, v in zip(values, q['prediction']))
                    expected = sorted((k for k in values if k in pool and k not in previous), key=lambda k: (prediction[k], k))[:10]
                    actual = [r['key'] for r in selection['nominations'] if r['arm'] == arm and r['block'] == block]
                    assert actual == expected
                    previous.update(expected)
                    S.update(expected)
                    observed_queries += len(values)
        S -= M
        assert set(selection['M']) == M and set(selection['S']) == S
        selected = sorted(M)+sorted(S)
        reference = known | M | S
        remaining = sorted(pool-reference)
        encoded = code_array(remaining)
        ref = code_array(sorted(reference))
        minimum = np.full(len(remaining), 12, dtype=np.int16)
        for start in range(0, len(remaining), 128):
            minimum[start:start+128] = np.count_nonzero(encoded[start:start+128, None] != ref[None], axis=2).min(1)
        counts = Counter(k >> 14 for k in reference)
        active = np.ones(len(remaining), dtype=bool)
        for key in selection['C']:
            options = np.flatnonzero(active & (minimum == minimum[active].max()))
            chosen = min(options, key=lambda i: (counts[remaining[int(i)] >> 14], remaining[int(i)]))
            assert key == remaining[int(chosen)]
            active[chosen] = False
            counts[key >> 14] += 1
            minimum = np.minimum(minimum, np.count_nonzero(encoded != encoded[chosen], axis=1))
            selected.append(key)
        assert selected == [int(keys[i]) for i in commitment['methods']['VNS']]
        totals.update({'M': len(M), 'S': len(S), 'C': len(selection['C']), 'complete_N1_anchors': selection['complete_measured_N1_anchors'],
                       'unfilled_nomination_slots': selection['unfilled_nomination_slots']})
        for method in ['initial', 'v2_R', 'VNS', 'greedy']:
            file = folder/'initial_evaluation.npz' if method == 'initial' else folder/method/'evaluation.npz'
            with np.load(file) as saved:
                assert saved['indices'].tolist() == spec['H'] and saved['truth'].tolist() == y[spec['H']].tolist()
                truth, pred = saved['truth'], saved['prediction']
                actual = [float(pearsonr(rankdata(truth), rankdata(pred)).statistic), float(np.mean(abs(truth-pred))), float(np.sqrt(np.mean((truth-pred)**2)))]
                record = records[spec['phase'], spec['seed'], method]
                assert all(abs(float(record[m])-a) < 1e-12 for m, a in zip(['spearman', 'mae', 'rmse'], actual))
                if method != 'initial':
                    train = spec['L']+commitment['methods'][method]
                    assert set(saved['train_indices']) == set(train) and not set(train) & H
                    with np.load(folder/method/'context/inputs.npz') as context:
                        order = sorted(train, key=lambda i: frame[i]['candidate_id'])
                        assert context['candidate_id'].tolist() == ids[order].tolist() and np.array_equal(context['labels'], y[order])
        phase_differences[spec['phase']].append(float(records[spec['phase'], spec['seed'], 'VNS']['spearman'])-float(records[spec['phase'], spec['seed'], 'v2_R']['spearman']))
    decision = read(OUT/'decision.json')
    for phase, seed in [('group', 2026110301), ('random', 2026110302)]:
        values = np.array(phase_differences[phase])
        draws = np.random.default_rng(seed).integers(0, 100, size=(10000, 100))
        CI = np.quantile(values[draws].mean(1), [.025, .975])
        reported = decision['phases'][phase]['VNS_minus_v2_R_spearman']
        assert abs(reported['mean']-values.mean()) < 1e-12 and np.allclose(reported['CI95'], CI, atol=1e-12, rtol=0)
    group, rand = [decision['phases'][p]['VNS_minus_v2_R_spearman'] for p in ['group', 'random']]
    assert decision['VNS_passed_registered_gate'] == (group['mean'] > 0 and group['CI95'][0] > 0 and rand['CI95'][0] >= -.01)
    ledger = read(OUT/'call_ledger.json')
    assert ledger['model_loads_attempted'] == 1 and ledger['contexts_attempted'] == ledger['contexts_completed'] == 800
    assert ledger['predicts_attempted'] == ledger['predicts_completed'] == sum(s['physical_prediction_blocks'] for s in specs)
    assert ledger['views_charged'] == ledger['views_completed'] == 8*ledger['predicts_attempted']
    assert read(OUT/'replay_weight_no_update.json')['parameter_versions_unchanged']
    base = OUT/'preserved_inputs'
    for relative, saved in read(base/'files.json').items():
        assert (ROOT/relative).read_bytes() == (base/saved).read_bytes(), relative
    return {'status': 'PASS_INDEPENDENT_OFFLINE_REPLAY_AUDIT', 'cells': 200, 'final_methods_evaluated': 600, 'baseline_evaluations': 200,
            'acquisition_prediction_blocks_checked': checked_blocks, 'search_query_rows_checked': observed_queries, 'selection_totals': dict(totals),
            'production_selector_or_metric_imports': False, 'candidate_lists_preserved': True, 'real_label_intakes': 0, 'R_reveals': 0,
            'CPU_seconds': time.process_time()-cpu, 'wall_seconds': time.time()-wall}
