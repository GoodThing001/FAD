"""Direct saved-record audit without importing search or selection validators."""
import argparse
from collections import Counter
import csv
import itertools
import json
import math
from pathlib import Path
import random
import time


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def records(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def word(value):
    return ''.join('ACGU'[(int(value) // 4**i) % 4] for i in range(11, -1, -1))


def number(value):
    return sum('ACGU'.index(base) * 4**i for i, base in enumerate(reversed(value)))


def dist(a, b):
    return sum(x != y for x, y in zip(word(a), word(b)))


def cell(value, anchors):
    d, region = min((dist(value, a), i) for i, a in enumerate(anchors))
    layer = 0 if d <= 1 else 1 if d == 2 else 2 if d <= 4 else 3
    return region*4 + layer


def doubles_of(value):
    text = word(value)
    output = []
    for first, second in itertools.combinations(range(12), 2):
        for a in 'ACGU':
            for b in 'ACGU':
                if a != text[first] and b != text[second]:
                    modified = list(text)
                    modified[first], modified[second] = a, b
                    output.append(number(''.join(modified)))
    return sorted(output)


def ranked_doubles(parent, choices, values):
    preferred, other = [], []
    text = word(parent)
    for child in choices:
        if child not in values:
            continue
        target = word(child)
        changed = [i for i in range(12) if text[i] != target[i]]
        support = [number(text[:i]+target[i]+text[i+1:]) for i in changed]
        complete = all(k in values for k in support)
        eps = values[child]-sum(values[k] for k in support)+values[parent] if complete else None
        qualified = complete and all(values[k] >= values[parent]-1e-6 for k in support) and values[child] < values[parent]-1e-6 and eps < 0
        if qualified:
            preferred.append((values[child], eps, child))
        else:
            other.append((values[child], child))
    return [r[2] for r in sorted(preferred)] + [r[1] for r in sorted(other)]


def audit_matrix(task, prediction):
    import numpy as np
    checked = 0
    for phase, expected in [('development', list(range(2026110201, 2026110231))), ('confirmation', list(range(2026110301, 2026110401)))]:
        summary = records(task / (phase+'_seed_metrics.csv'))
        assert [int(r['seed']) for r in summary] == expected
        benefits = []
        for seed, row in zip(expected, summary):
            comparisons = records(task / phase / str(seed) / 'common_prefix.csv')
            means = {a: [] for a in ('G', 'R0', 'D0', 'R1', 'D1')}
            for block in range(8):
                trajectories = {}
                for arm in means:
                    trace = np.load(task / phase / str(seed) / f'block_{block}' / arm / 'queries.npz')
                    keys = list(map(int, trace['key']))
                    assert len(keys) == len(set(keys)) <= 4096
                    assert all(prediction[k] == float(v) for k, v in zip(keys, trace['prediction']))
                    trajectories[arm] = trace['prediction']
                    checked += len(keys)
                common = min(len(v) for v in trajectories.values())
                for arm, values in trajectories.items():
                    entry = next(r for r in comparisons if r['arm'] == arm and int(r['block']) == block)
                    score = float(min(values[:common]))
                    assert int(entry['common_queries']) == common and float(entry['min_pred_common']) == score
                    means[arm].append(score)
            for arm, values in means.items():
                assert math.isclose(float(row[arm]), sum(values)/8, abs_tol=1e-12)
            benefits.append(float(row['R1'])-float(row['D1']))
        paired = read(task / (phase+'_paired.json'))[0]
        rng = np.random.default_rng(2026110801)
        values = np.asarray(benefits)
        samples = values[rng.integers(0, len(values), (10000, len(values)))].mean(axis=1)
        assert math.isclose(paired['mean_benefit'], float(values.mean()), abs_tol=1e-12)
        assert np.allclose(paired['CI95'], np.quantile(samples, [.025, .975]), atol=1e-12, rtol=0)
    return checked


def audit_packet(task, root, fixture=False):
    import numpy as np
    cpu, wall = time.process_time(), time.perf_counter()
    packet = task / 'main'
    manifest = read(packet / 'manifest.json')
    assert manifest['fixture_only'] is fixture
    assert manifest['measurement_submission_authorized'] is False
    actual = records(packet / 'candidates_1000.csv')
    assert len(actual) == len({r['candidate_id'] for r in actual}) == len({r['sequence'] for r in actual}) == 1000
    reference = read(root / 'data/latest_20261021/reference.json')
    positions = reference['mutation_positions_1based']
    source = records(root / 'data/latest_20261021/dataset.csv')
    known = {number(''.join(r['Sequence'][i-1] for i in positions)): r for r in source}
    original_R = [r for r in records(root / 'reports/one_shot_1000_design_v1_20261030/candidates_1000.csv') if r['R_external_holdout'] == 'True']
    delivered_R = [r for r in actual if r['R_external_holdout'] == 'True']
    assert [(r['candidate_id'], r['sequence']) for r in delivered_R] == [(r['candidate_id'], r['sequence']) for r in original_R]
    R = {number(''.join(r['sequence'][i-1] for i in positions)) for r in original_R}
    by_key = {int(r['key']): r for r in actual}
    for value, row in by_key.items():
        assert row['code'] == word(value) and len(row['sequence']) == 149
        assert ''.join(row['sequence'][p-1] for p in positions) == word(value)
        assert all(row['sequence'][i] == reference['reference_sequence'][i] for i in range(149) if i+1 not in positions)
        assert set(row['sequence']) <= set('ACGU') and value not in known
        assert row['gbsa'] == row['dock'] == '' and row['protocol_id'] == 'PENDING_PROTOCOL'
        assert row['measurement_status'] == 'pending'
    assert len(R) == 100 and set(by_key) & R == R
    template = records(packet / 'labels_return_template.csv')
    assert len(template) == 1000 and all(not r['gbsa'] and not r['failure_reason'] and not r['QC'] for r in template)
    assert [(r['candidate_id'], r['sequence']) for r in template] == [(r['candidate_id'], r['sequence']) for r in actual]
    order = actual[:]
    random.Random(2026110601).shuffle(order)
    assert [r['candidate_id'] for r in records(packet / 'measurement_order.csv')] == [r['candidate_id'] for r in order]
    fasta = (packet / 'candidates_1000.fasta').read_text(encoding='utf-8').splitlines()
    assert fasta == [piece for row in actual for piece in ('>'+row['candidate_id'], row['sequence'])]
    saved = np.load(task / 'predictions.npz')
    prediction = dict(zip(map(int, saved['keys']), map(float, saved['prediction'])))
    assert np.isfinite(saved['prediction']).all() and list(map(int, saved['keys'])) == sorted(prediction)
    X = {int(r['key']) for r in records(task / 'candidate_pool.csv')}
    assert set(prediction) == X and not X & R
    for value, row in by_key.items():
        if value not in R:
            assert float(row['pred_gbsa']) == prediction[value]
    if not fixture:
        assert len(X) == 153137
        blocks = sorted((task / 'prediction_blocks').glob('*.npz'))
        assert len(blocks) == 599
        concatenated = []
        for path in blocks:
            block = np.load(path)
            assert block['raw_views'].shape == (8, len(block['keys']))
            assert np.allclose(block['raw_views'].mean(axis=0), block['prediction'], atol=1e-5, rtol=1e-5)
            assert all(prediction[int(k)] == float(v) for k, v in zip(block['keys'], block['prediction']))
            concatenated.extend(map(int, block['keys']))
        assert concatenated == sorted(X)
        ledger = read(task / 'call_ledger.json')
        assert ledger['model_loads_attempted'] == ledger['contexts_attempted'] == 1
        assert ledger['predicts_attempted'] == ledger['predicts_completed'] == 599
        assert ledger['views_charged'] == ledger['views_completed'] == 4792
    anchors = [int(r['key']) for r in records(packet / 'anchors.csv')]
    assert len(anchors) == len(set(anchors)) == 8 and set(anchors) <= set(known)
    eligible = sorted(known, key=lambda k: (float(known[k]['gbsa']), k, known[k]['candidate_id']))[:501]
    preanchors = [eligible.pop(0)]
    for _ in range(31):
        next_parent = min(eligible, key=lambda k: (-min(dist(k, previous) for previous in preanchors), float(known[k]['gbsa']), k, known[k]['candidate_id']))
        eligible.remove(next_parent)
        preanchors.append(next_parent)
    def stall_order(parent):
        text = word(parent)
        singles = [number(text[:i]+base+text[i+1:]) for i in range(12) for base in 'ACGU' if base != text[i]]
        return max(0., prediction[parent]-min(prediction[k] for k in singles)), prediction[parent], parent
    finalists = sorted(preanchors, key=stall_order)[:16]
    selected_anchors = [finalists.pop(0)]
    for _ in range(7):
        next_parent = min(finalists, key=lambda k: (-min(dist(k, previous) for previous in selected_anchors), stall_order(k)))
        finalists.remove(next_parent)
        selected_anchors.append(next_parent)
    assert anchors == selected_anchors
    relations = records(packet / 'mechanism_relations.csv')
    assert len(relations) == 400
    for index, parent in enumerate(anchors):
        group = [r for r in relations if int(r['anchor_block']) == index]
        assert Counter(r['role'] for r in group) == {'single': 36, 'directed_double': 7, 'random_double': 7}
        singles = {int(r['key']) for r in group if r['role'] == 'single'}
        expected = set()
        parent_word = word(parent)
        for position in range(12):
            for base in 'ACGU':
                if base != parent_word[position]:
                    expected.add(number(parent_word[:position]+base+parent_word[position+1:]))
        assert singles == expected
        expected_doubles = doubles_of(parent)
        assert [int(r['key']) for r in group if r['role'] == 'directed_double'] == ranked_doubles(parent, expected_doubles, prediction)[:7]
        assert [int(r['key']) for r in group if r['role'] == 'random_double'] == random.Random(2026110701+preanchors.index(parent)).sample(expected_doubles, 7)
        for row in group:
            value = int(row['key'])
            assert dist(parent, value) == (1 if row['role'] == 'single' else 2)
            support = 'D0' if value in known else 'R' if value in R else 'NEW'
            assert row['support'] == support
            if support == 'NEW':
                assert by_key[value]['exclusive_layer'] == 'M'
            if row['role'] == 'directed_double':
                changed = [i for i, (a, b) in enumerate(zip(parent_word, word(value))) if a != b]
                intermediates = [number(parent_word[:i]+word(value)[i]+parent_word[i+1:]) for i in changed]
                epsilon = prediction[value]-sum(prediction[c] for c in intermediates)+prediction[parent]
                assert math.isclose(float(row['predicted_epsilon']), epsilon, abs_tol=1e-12)
                qualified = all(prediction[c] >= prediction[parent]-1e-6 for c in intermediates) and prediction[value] < prediction[parent]-1e-6 and epsilon < 0
                assert (row['flag'] == 'QUALIFIED') == qualified
    nominations = records(packet / 'arm_nominations.csv')
    assert len(nominations) == 400
    all_comparisons = records(task / 'prospective/common_prefix.csv')
    query_count = 0
    for arm in ('G', 'R0', 'D0', 'R1', 'D1'):
        nominated_before = set()
        arm_rows = [r for r in nominations if r['arm'] == arm]
        assert len(arm_rows) == len({r['key'] for r in arm_rows}) == 80
        assert [int(r['logical_order']) for r in arm_rows] == list(range(1, 81))
        for block_index in range(8):
            folder = task / f'prospective/block_{block_index}' / arm
            trace = np.load(folder / 'queries.npz')
            metadata = read(folder / 'summary.json')
            keys = list(map(int, trace['key']))
            assert len(keys) == len(set(keys)) <= metadata['cap'] and set(keys) <= X
            assert all(float(v) == prediction[int(k)] for k, v in zip(trace['key'], trace['prediction']))
            assert metadata['initial_points'] == [anchors[block_index]] + random.Random(2026110501*16+block_index).sample(sorted(X-set(known)), 7)
            for k, p, reason in zip(keys, trace['parent'], trace['reason']):
                if int(reason) in (1, 2):
                    assert dist(k, int(p)) == int(reason)
            scored = dict(zip(keys, map(float, trace['prediction'])))
            available = sorted((k for k in keys if k not in known and k not in R and k not in nominated_before), key=lambda k: (scored[k], k))[:10]
            actual_group = sorted((r for r in arm_rows if int(r['anchor_block']) == block_index), key=lambda r: int(r['block_rank']))
            assert [int(r['key']) for r in actual_group] == available
            nominated_before.update(available)
            comparison = next(r for r in all_comparisons if r['arm'] == arm and int(r['block']) == block_index)
            common = int(comparison['common_queries'])
            assert int(comparison['actual_queries']) == len(keys)
            assert common == min(int(r['actual_queries']) for r in all_comparisons if int(r['block']) == block_index)
            assert float(comparison['min_pred_common']) == min(scored[k] for k in keys[:common])
            expected_archive = {}
            if arm.endswith('1'):
                for k in keys:
                    expected_archive.setdefault(str(cell(k, anchors)), []).append(k)
                expected_archive = {c: sorted(v, key=lambda k: (scored[k], k))[:4] for c, v in expected_archive.items()}
            assert metadata['archive'] == expected_archive
            random_stream = random.Random(2026110501*64+block_index*2+1)
            archive_uses = {}
            for event in read(folder / 'events.json'):
                prefix = keys[:int(event['queries_after'])]
                paid = {k: scored[k] for k in prefix}
                parent = int(event['parent'])
                if 'random_landing_frozen' in event:
                    all_doubles = [k for k in doubles_of(parent) if k in X]
                    landing = random_stream.choice(all_doubles) if all_doubles else None
                    assert event['random_landing_frozen'] == landing
                if event.get('directed_record'):
                    choices = [k for k in prefix if dist(parent, k) == 2]
                    assert event['directed_record']['key'] == ranked_doubles(parent, choices, paid)[0]
                if event['action'] in ('archive_restart', 'archive_idle_restart'):
                    current = {}
                    for k in prefix:
                        current.setdefault(cell(k, anchors), []).append(k)
                    chosen_cell = min(current, key=lambda c: (archive_uses.get(c, 0), c))
                    assert event['restart_cell'] == chosen_cell
                    assert event['selected'] == min(current[chosen_cell], key=lambda k: (paid[k], k))
                    archive_uses[chosen_cell] = archive_uses.get(chosen_cell, 0)+1
            query_count += len(keys)
    M = {int(r['key']) for r in relations}-set(known)-R
    S = {int(r['key']) for r in nominations}-set(known)-R-M
    C_rows = [r for r in actual if r['exclusive_layer'] == 'C']
    assert {int(r['key']) for r in actual if r['exclusive_layer'] == 'M'} == M
    assert {int(r['key']) for r in actual if r['exclusive_layer'] == 'S'} == S
    assert len(C_rows) == 900-len(M)-len(S) >= 100
    rng = random.Random(20261102)
    uniform = set()
    while len(uniform) < 32768:
        value = rng.randrange(4**12)
        if value not in known and value not in R:
            uniform.add(value)
    support = set(known) | M | S
    remaining = sorted(uniform-support-R)
    def matrix(values):
        return np.asarray([['ACGU'.index(b) for b in word(v)] for v in values], dtype=np.uint8)
    values, reference_values = matrix(remaining), matrix(sorted(support))
    minimum = np.full(len(remaining), 12, dtype=np.int16)
    for start in range(0, len(remaining), 128):
        for other in range(0, len(reference_values), 512):
            d = np.count_nonzero(values[start:start+128, None] != reference_values[None, other:other+512], axis=2).min(axis=1)
            minimum[start:start+128] = np.minimum(minimum[start:start+128], d)
    counts = Counter(word(v)[:5] for v in support)
    active = np.ones(len(remaining), dtype=bool)
    for row in C_rows:
        maximum = minimum[active].max()
        options = np.flatnonzero(active & (minimum == maximum))
        choice = min(options, key=lambda i: (counts[word(remaining[int(i)])[:5]], remaining[int(i)]))
        assert int(row['key']) == remaining[int(choice)]
        active[choice] = False
        counts[word(remaining[int(choice)])[:5]] += 1
        minimum = np.minimum(minimum, np.count_nonzero(values != values[choice], axis=1))
    matrix_queries = audit_matrix(task, prediction) if not fixture else 0
    return {'status': 'PASS_INDEPENDENT_CPU_FIXTURE_AUDIT' if fixture else 'PASS_INDEPENDENT_DELIVERY_AUDIT',
            'fixture_only': fixture, 'candidates': 1000, 'R_count': 100, 'nonR_count': 900,
            'mechanism_relations': len(relations), 'logical_nominations': len(nominations),
            'search_query_rows_checked': query_count, 'coverage_rows_reselected': len(C_rows),
            'development_confirmation_queries_checked': matrix_queries,
            'production_validator_imports': False, 'real_labels_received': 0, 'R_truth_reads': 0,
            'CPU_seconds': time.process_time()-cpu, 'wall_seconds': time.perf_counter()-wall}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', type=Path, required=True)
    parser.add_argument('--fixture', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[3]
    receipt = audit_packet(args.task, root, args.fixture)
    with args.output.open('x', encoding='utf-8') as handle:
        json.dump(receipt, handle, ensure_ascii=False, indent=2)
    print(json.dumps(receipt, ensure_ascii=False))


if __name__ == '__main__':
    main()
