"""Connect delivered candidate identities and risks to saved native predictions."""
import csv
import json
from pathlib import Path
import time
import numpy as np
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[2]
TAG = 'one_shot_1000_predict_gain_v2_20261031'
OUT = ROOT / 'reports' / TAG
POSITIONS = (115, 116, 117, 118, 119, 133, 134, 135, 136, 137, 138, 139)


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def code_string(value):
    return ''.join('ACGU'[int(v)] for v in value)


def identifier(key):
    return 'PGV2_' + str(int(key.translate(str.maketrans('ACGU', '0123')), 4)).zfill(8)


def query_records(folder):
    records = {}
    for path in sorted(folder.glob('[0-9][0-9][0-9][0-9].npz')):
        with np.load(path) as saved:
            for index, (code, name, prediction) in enumerate(zip(saved['codes'], saved['candidate_id'], saved['prediction'])):
                key = code_string(code)
                assert key not in records
                records[key] = {'native_query_id': str(name), 'pred_gbsa': float(prediction),
                                'query_file': path.relative_to(OUT).as_posix(), 'query_row_zero_based': index}
    return records


def nearest(query, train):
    result = np.full(len(query), 12, dtype=np.uint8)
    for start in range(0, len(train), 512):
        distance = np.zeros((len(query), len(train[start:start+512])), dtype=np.uint8)
        for position in range(12):
            distance += query[:, position, None] != train[None, start:start+512, position]
        result = np.minimum(result, distance.min(axis=1))
    return result


def risk_features(query, train, prediction):
    onehot = np.equal(query[:, :, None], np.arange(4)).reshape(len(query), 48)
    seen_a = {tuple(v[:5]) for v in train}
    seen_b = {tuple(v[5:]) for v in train}
    return np.column_stack((onehot, prediction, nearest(query, train),
                            [tuple(v[:5]) in seen_a for v in query], [tuple(v[5:]) in seen_b for v in query])).astype(np.float64)


def main():
    assert (OUT / 'complete_process_tree_costs.json').exists()
    start = time.time()
    cpu = time.process_time()
    generation = OUT / 'generation'
    context = generation / 'D0_context'
    d0 = np.load(OUT / 'D0_inputs.npz')
    inputs = np.load(context / 'inputs.npz')
    np.testing.assert_array_equal(inputs['candidate_id'], d0['candidate_id'])
    np.testing.assert_array_equal(inputs['labels'], d0['y'])
    np.testing.assert_array_equal(inputs['codes'], d0['encoded'])
    assert read(context / 'context.json')['seed'] == 20261030
    native = query_records(context / 'P2_all')
    extras = query_records(context / 'selected_extras_and_R')
    assert not native.keys() & extras.keys()
    native.update(extras)
    predictions = read(generation / 'all_predictions.json')
    assert native.keys() == predictions.keys()
    for key, value in native.items():
        assert value['native_query_id'] == identifier(key)
        assert value['pred_gbsa'] == predictions[key]
    pool_keys = set(read(generation / 'P2_keys.json'))
    observed_pool = set()
    with (generation / 'P2_candidates.csv').open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            key = row['code']
            assert key in pool_keys and key not in observed_pool
            observed_pool.add(key)
            assert row['candidate_id'] == identifier(key)
            assert ''.join(row['sequence'][p-1] for p in POSITIONS) == key
            assert float(row['pred_gbsa']) == native[key]['pred_gbsa']
    assert observed_pool == pool_keys
    aliases = []
    r_original = read(OUT / 'main/R100_frozen.json')['rows']
    r_identity = {row['candidate_id']: row['sequence'] for row in r_original}
    for name in ['main', 'family_control_NOT_FOR_MEASUREMENT']:
        with (OUT / name / 'candidates_1000.csv').open(encoding='utf-8-sig', newline='') as stream:
            for row in csv.DictReader(stream):
                key = row['code']
                assert ''.join(row['Sequence'][p-1] for p in POSITIONS) == key
                assert float(row['pred_gbsa']) == native[key]['pred_gbsa']
                is_r = row['R_external_holdout'] == 'True'
                if is_r:
                    assert r_identity[row['candidate_id']] == row['Sequence']
                else:
                    assert row['candidate_id'] == native[key]['native_query_id']
                aliases.append({'batch_id': row['batch_id'], 'candidate_id': row['candidate_id'],
                                'sequence': row['Sequence'], 'code': key, 'R_external_holdout': is_r, **native[key]})
    assert len(aliases) == 2000 and sum(row['R_external_holdout'] for row in aliases) == 200
    with (OUT / 'candidate_prediction_source_mapping.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(aliases[0]))
        writer.writeheader()
        writer.writerows(aliases)
    method = read(generation / 'selection.json')['method']
    assert method in ['R', 'E']
    checked_folds = 0
    if method == 'E':
        saved = np.load(generation / 'selection_weights.npz')
        risk = saved['risk']
        rank2 = np.rint(2 * rankdata(risk, method='average')).astype(np.int64)
        denominator = 1 if np.ptp(risk) == 0 else int(rank2.max() - rank2.min())
        numerator = np.ones(len(risk), dtype=np.int64) if np.ptp(risk) == 0 else denominator + rank2 - rank2.min()
        np.testing.assert_array_equal(saved['numerator'], numerator)
        assert int(saved['denominator']) == denominator
        uq_keys = read(generation / 'UQ8192.json')
        uq = np.array([['ACGU'.index(base) for base in key] for key in uq_keys], dtype=np.uint8)
        np.testing.assert_array_equal(saved['reference_codes'], uq)
        evidence = generation / 'E_contexts'
        error = np.load(evidence / 'error_risk.npz')
        np.testing.assert_array_equal(risk, error['risk'])
        np.testing.assert_array_equal(error['OOF_absolute_error'], np.abs(d0['y'] - error['OOF_prediction']))
        covered = []
        for fold, spec in enumerate(read(evidence / 'OOF_folds.json')):
            train = np.array(spec['train_local_to_L'], dtype=int)
            test = np.array(spec['validation_local_to_L'], dtype=int)
            assert not set(train) & set(test) and set(train) | set(test) == set(range(2004))
            covered.extend(test.tolist())
            fold_folder = evidence / f'fold_{fold}'
            fold_input = np.load(fold_folder / 'inputs.npz')
            np.testing.assert_array_equal(fold_input['candidate_id'], d0['candidate_id'][train])
            np.testing.assert_array_equal(fold_input['labels'], d0['y'][train])
            query = query_records(fold_folder / 'OOF')
            expected = np.array([query[str(key)]['pred_gbsa'] for key in d0['codes'][test]])
            np.testing.assert_array_equal(expected, error['OOF_prediction'][test])
            np.testing.assert_array_equal(error['OOF_features'][test], risk_features(d0['encoded'][test], d0['encoded'][train], expected))
            checked_folds += 1
        assert sorted(covered) == list(range(2004))
        reference_query = query_records(context / 'E_reference')
        expected = np.array([reference_query[key]['pred_gbsa'] for key in uq_keys])
        np.testing.assert_array_equal(error['reference_features'], risk_features(uq, d0['encoded'], expected))
    receipt = {'status': 'PASS_NATIVE_PREDICTION_PROVENANCE_AND_GENERATION_RISK',
               'native_predictions_linked': len(native), 'P2_CSV_rows_checked': len(pool_keys),
               'delivered_prediction_links': len(aliases), 'original_R_identities_linked': 100,
               'generation_E_OOF_folds_checked': checked_folds, 'new_model_calls': 0,
               'wall_seconds': time.time() - start, 'CPU_seconds': time.process_time() - cpu}
    (OUT / 'prediction_provenance_audit.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(receipt))


if __name__ == '__main__':
    main()
