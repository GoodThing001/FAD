"""CPU receipt registration and controlled release for the real-label comparison."""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import csv
import json
import math
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    __package__ = 'scripts.reproduction.real_label_gain_20261109'

ROOT = Path(__file__).resolve().parents[3]
TAG = 'real_label_gain_20261109'
BATCH = 'one_shot_1000_predict_gain_v2_20261031'
PROTOCOL = 'FAD_D0_MMGBSA_COMPATIBLE_20261109'
STANDARD = ['candidate_id', 'Sequence', 'gbsa', 'dock', 'length']


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def csv_write(path, records, fields):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def protocol_spec():
    return {
        'protocol_id': PROTOCOL, 'approval_status': 'APPROVED',
        'approved_by': 'User confirmed unchanged historical calculation workflow, units and aggregation on 2026-11-09 and authorized this experiment.',
        'target': 'gbsa', 'direction': 'minimize',
        'units': 'Same units as fad_latest_20261021; original physical unit string was not supplied.',
        'old_label_compatibility': 'User explicitly confirmed both v2 and facs supplementary results use the original 2004-row calculation convention.',
        'computation_method': 'User-confirmed unchanged D0 MMGBSA method; implementation details not supplied. This protocol_id is an internal compatibility registration, not a laboratory-issued identifier.',
        'system_definition': 'Same 149nt RNA scaffold and target system as D0, with design positions115-119/133-139; user-confirmed unchanged calculation workflow.',
        'conformation_handling': 'User-confirmed same aggregation convention as D0; individual conformation IDs and counts not supplied.',
        'qc_rules': 'Pass in this intake means user-reported completed calculation plus finite observed GBSA, exact frozen sequence identity and scaffold/length checks. Independent laboratory QC evidence was not supplied and is not asserted.',
        'failure_rules': 'Missing/nonfinite results are not training labels; explicit fail requires a reason. No numeric replacement or prediction imputation.',
        'recalculation_rules': 'Do not overwrite an existing result. Corrections require candidate_id, incremented revision, supersedes_revision and reason; same bound computation convention.',
    }


def make_return_records(candidates, measurements, r_ids):
    from scripts.reproduction.one_shot_1000_v2_handoff_20261101.records import FIELDS
    lookup = {r['candidate_id']: r for r in candidates}
    assert len(lookup) == len(candidates)
    assert len(measurements) == len(lookup) == len({r['candidate_id'] for r in measurements})
    assert {r['candidate_id'] for r in measurements} == set(lookup)
    result = []
    for measurement in measurements:
        cid = measurement['candidate_id']
        assert measurement['Sequence'] == lookup[cid]['Sequence'], 'FULL_SEQUENCE_MISMATCH'
        assert len(measurement['Sequence']) == 149 and set(measurement['Sequence']) <= set('ACGU')
        assert math.isfinite(float(measurement['gbsa'])), 'NONFINITE_TRUE_GBSA'
        row = {field: '' for field in FIELDS}
        row.update(batch_id=BATCH, candidate_id=cid, sequence=measurement['Sequence'],
                   gbsa=measurement['gbsa'], measurement_status='pass', protocol_id=PROTOCOL,
                   QC='pass', result_revision='1', R_external_holdout=str(cid in r_ids))
        result.append(row)
    return result


def prepare(root=ROOT):
    from scripts.reproduction.one_shot_1000_v2_handoff_20261101 import binding, intake
    from scripts.reproduction.one_shot_1000_v2_handoff_20261101.records import FIELDS
    out = root / 'reports' / TAG
    assert not (out / 'intake_receipt.json').exists(), 'INTAKE_ALREADY_REGISTERED'
    manifest = read(root / 'data/measurement_returns/v2_20261109/manifest.json')
    supplement = read(root / 'data/measurement_returns/facs_supplement_20261109/manifest.json')
    assert manifest['compatibility']['status'] == supplement['compatibility']['status'] == 'USER_CONFIRMED_SAME_AS_FAD_LATEST_20261021'
    assert read(root / 'evidence/measurement_return_v2_20261109/independent_audit.json')['status'] == 'PASS'
    assert read(root / 'evidence/facs_supplement_20261109/independent_audit.json')['status'] == 'PASS'
    candidates = rows(root / 'data/latest_20261021/pending_candidates_1000_predict_gain_v2_20261031.csv')
    r_ids = {r['candidate_id'] for r in candidates if r['R_external_holdout'] == 'True'}
    nonr = rows(root / 'data/measurement_returns/v2_20261109/nonR/returned_900.csv')
    sealed = rows(root / 'data/measurement_returns/v2_20261109/sealed_R/returned_100.csv')
    assert len(r_ids) == len(sealed) == 100 and len(nonr) == 900
    assert {r['candidate_id'] for r in sealed} == r_ids
    records = make_return_records(candidates, nonr + sealed, r_ids)
    specification = protocol_spec()
    binding.validate_spec(PROTOCOL, specification)
    write(out / 'protocol_specification.json', specification)
    write(out / 'measurement_provenance.json', {
        'protocol_identifier_role': 'Internal compatibility registration; no laboratory-issued identifier supplied.',
        'v2_user_confirmation': manifest['compatibility'], 'supplement_user_confirmation': supplement['compatibility'],
        'measurement_QC_document': None, 'intake_QC': 'Finite true values and exact identities, based on user-reported completed compatible calculations.',
        'unknown_fields_preserved_empty': ['job_id', 'conformation_id', 'calculation_seed'],
        'supplement_is_separate_from_v2': True,
    })
    packet = binding.bind_protocol(root, PROTOCOL, specification)
    incoming = out / 'restricted_intake/returned_1000.csv'
    assert not incoming.exists()
    csv_write(incoming, records, FIELDS)
    receipt = intake.receive(root, incoming)
    export = out / 'formal_nonR_export.csv'
    export_receipt = intake.export_non_r(root, export)
    formal = rows(export)
    assert len(formal) == 900
    expected = {r['candidate_id']: r for r in nonr}
    assert set(expected) == {r['candidate_id'] for r in formal} and not set(expected) & r_ids
    for row in formal:
        assert row['sequence'] == expected[row['candidate_id']]['Sequence']
        assert float(row['gbsa']) == float(expected[row['candidate_id']]['gbsa'])
    csv_write(out / 'formal_nonR_standard.csv', nonr, STANDARD)
    result = dict(receipt, protocol_id=PROTOCOL, handoff_directory=packet['handoff_directory'],
                  nonR_export=export_receipt, supplemental_rows=379, R_labels_revealed=False,
                  model_calls_added=0, independent_measurement_QC_supplied=False)
    write(out / 'intake_receipt.json', result)
    return result


def cpu_tests():
    from scripts.reproduction.one_shot_1000_v2_handoff_20261101.binding import validate_spec
    validate_spec(PROTOCOL, protocol_spec())
    candidates = [{'candidate_id': 'n1', 'Sequence': 'A'*149}, {'candidate_id': 'r1', 'Sequence': 'C'*149}]
    measured = [dict(r, gbsa='-1') for r in candidates]
    good = make_return_records(candidates, measured, {'r1'})
    assert [r['R_external_holdout'] for r in good] == ['False', 'True']
    assert all(not r[k] for r in good for k in ('job_id', 'conformation_id', 'calculation_seed'))
    cases = [measured[:1], [measured[0], measured[0]],
             [dict(measured[0], Sequence='G'*149), measured[1]],
             [dict(measured[0], gbsa='nan'), measured[1]],
             [dict(measured[0], candidate_id='unknown'), measured[1]]]
    for bad in cases:
        try:
            make_return_records(candidates, bad, {'r1'})
        except (AssertionError, ValueError, KeyError):
            pass
        else:
            raise AssertionError('INVALID_FIXTURE_ACCEPTED')
    return {'status': 'PASS', 'checks': 8, 'fixture_only': True, 'model_calls_added': 0}


def canonical(records):
    return sorted([(r['candidate_id'], r.get('Sequence', r.get('sequence')),
                    float(r['gbsa'])) for r in records])


def verify_prediction_evidence(root, plan, frozen, ctx):
    import numpy as np
    out = root / 'reports' / TAG
    groups = {name: rows(root / path) for name, path in plan['inputs'].items()}
    expected_r = sorted(ctx.R, key=lambda cid: ctx.by_id[cid]['code'])
    assert [r['candidate_id'] for r in sorted(groups['R'], key=lambda r: r['code'])] == expected_r
    for r in groups['R']:
        assert r['Sequence'] == ctx.by_id[r['candidate_id']]['sequence']
    assert canonical(groups['D0']) == canonical(rows(root / 'data/latest_20261021/dataset.csv'))
    assert canonical(groups['N']) == canonical(rows(out / 'formal_nonR_export.csv'))
    assert canonical(groups['S']) == canonical(rows(root / 'data/measurement_returns/facs_supplement_20261109/new_unique_379.csv'))
    all_training = groups['D0'] + groups['N'] + groups['S']
    assert len(all_training) == 3283 == len({r['candidate_id'] for r in all_training}) == len({r['Sequence'] for r in all_training})
    assert not ctx.R & {r['candidate_id'] for r in all_training}
    positions = (115, 116, 117, 118, 119, 133, 134, 135, 136, 137, 138, 139)
    def code(r):
        return ''.join(r['Sequence'][i-1] for i in positions)
    def code_array(records):
        return np.asarray([['ACGU'.index(x) for x in code(r)] for r in records], dtype=np.uint8)
    def verify(folder, training, query):
        training = sorted(training, key=lambda r: r['candidate_id'])
        query = sorted(query, key=code)
        assert rows(folder / 'training_rows.csv') == training
        prediction = rows(folder / 'predictions.csv')
        assert [r['candidate_id'] for r in prediction] == [r['candidate_id'] for r in query]
        assert [r['sequence'] for r in prediction] == [r['Sequence'] for r in query]
        p = np.asarray([float(r['pred_gbsa']) for r in prediction])
        assert np.isfinite(p).all()
        with np.load(folder / 'context/inputs.npz', allow_pickle=False) as inputs:
            assert np.array_equal(inputs['candidate_id'], [r['candidate_id'] for r in training])
            assert np.array_equal(inputs['labels'], [float(r['gbsa']) for r in training])
            assert np.array_equal(inputs['codes'], code_array(training))
        assert read(folder / 'context/context.json')['seed'] == 20261030
        with np.load(folder / 'context/query/0000.npz', allow_pickle=False) as actual:
            assert np.array_equal(actual['candidate_id'], [r['candidate_id'] for r in query])
            assert np.array_equal(actual['codes'], code_array(query))
            assert np.array_equal(actual['prediction'], p)
            assert actual['raw_views'].shape == (8, len(query))
            assert np.allclose(actual['raw_views'].mean(axis=0), p, atol=1e-5, rtol=1e-5)
        assert not {r['candidate_id'] for r in training} & {r['candidate_id'] for r in query}
        return training, [dict(candidate_id=r['candidate_id'], sequence=r['sequence'], pred_gbsa=float(r['pred_gbsa'])) for r in prediction]
    splits = read(root / 'configs/experiments' / TAG / 'shared_splits.json')
    assert len(splits) == 30
    for split in splits:
        selected, held = set(split['train_ids']), set(split['val_ids'])
        assert len(selected) == 720 and len(held) == 180 and not selected & held
        assert selected | held == {r['candidate_id'] for r in groups['N']}
        added = [r for r in groups['N'] if r['candidate_id'] in selected]
        query = [r for r in groups['N'] if r['candidate_id'] in held]
        training_groups = {'A': groups['D0'], 'B': groups['D0'] + added,
                           'C': groups['D0'] + added + groups['S']}
        folder = out / 'internal' / str(split['seed'])
        truth = rows(folder / 'validation_truth.csv')
        assert canonical(truth) == canonical(query)
        for name, training in training_groups.items():
            verify(folder / name, training, query)
    training_groups = {'A': groups['D0'], 'B': groups['D0'] + groups['N'], 'C': all_training}
    final_records = {}
    for name, training in training_groups.items():
        actual_training, prediction = verify(out / 'final' / name, training, groups['R'])
        assert frozen['arms'][name]['training_rows'] == actual_training
        assert frozen['arms'][name]['training_candidate_ids'] == [r['candidate_id'] for r in actual_training]
        assert frozen['arms'][name]['predictions'] == prediction
        final_records[name] = prediction
    assert len(list((out / 'internal').glob('*/*/predictions.csv'))) == 90
    assert len(list((out / 'final').glob('*/predictions.csv'))) == 3
    return training_groups, final_records


def finalize(root=ROOT):
    from scripts.reproduction.one_shot_1000_v2_handoff_20261101.storage import Context
    from scripts.reproduction.one_shot_1000_v2_handoff_20261101.evaluation import (
        freeze_evaluation, reveal_r, query_contract, string_rows)
    from scripts.reproduction.one_shot_1000_v2_handoff_20261101.intake import non_r_records
    from .statistics import summarize
    out = root / 'reports' / TAG
    cfg = root / 'configs/experiments' / TAG
    assert not (out / 'finalization_receipt.json').exists(), 'FINALIZATION_ALREADY_COMPLETE'
    audit = read(out / 'pre_reveal_audit.json')
    assert audit['status'] == 'PASS'
    plan = read(cfg / 'frozen_plan.json')
    assert read(out / 'prediction_complete.json')['contexts'] == 93
    ledger = read(out / 'call_ledger.json')
    assert ledger == plan['limits'], 'ALL_BUDGETED_CONTEXTS_AND_PREDICTIONS_MUST_BE_COMPLETE'
    ctx = Context(root, require_protocol=True)
    assert ctx.protocol == PROTOCOL and ctx.public_state()['received_total'] == 1000
    assert not (ctx.store / 'R_revealed.json').exists(), 'R_ALREADY_REVEALED'
    frozen = read(out / 'final/frozen_three_arms.json')
    assert frozen['status'] == 'FROZEN' and set(frozen['arms']) == {'A', 'B', 'C'}
    assert frozen['seed'] == 20261030 and frozen['scorer_identity'] == read(cfg / 'scorer.json')
    assert frozen['scorer_identity'] == read(root / 'configs/experiments' / BATCH / 'scorer.json')
    assert frozen['query_contract'] == query_contract(ctx)
    assert frozen['R_labels_read'] is False and frozen['all_internal_contexts_complete'] is True
    training, predictions = verify_prediction_evidence(root, plan, frozen, ctx)
    nonr_snapshot = string_rows(non_r_records(ctx))
    assert rows(out / 'formal_nonR_export.csv') == nonr_snapshot
    gate = out / 'final/local_three_arm_gate.json'
    assert not gate.exists()
    write(gate, {'status': 'FROZEN_THREE_ARM_EVIDENCE_VERIFIED', 'frozen_worker_record': frozen,
                 'pre_reveal_audit': audit, 'all_93_actual_inputs_and_predictions_verified': True,
                 'R_labels_read': False, 'registered_at': datetime.now(timezone.utc).isoformat()})
    for name, role in [('A', 'old_T_D0'), ('B', 'new_T_D0_plus_valid_nonR')]:
        record = {'status': 'FROZEN', 'role': role, 'model_id': TAG + '_' + name,
                  'dataset_id': 'fad_latest_20261021', 'target': 'gbsa', 'frozen_at': frozen['frozen_at'],
                  'scorer_identity': frozen['scorer_identity'],
                  'training_candidate_ids': sorted(r['candidate_id'] for r in training[name]),
                  'base_data_sha256': ctx.identity['data_sha256'], 'seed': 20261030,
                  'query_contract': query_contract(ctx), 'nonR_training_rows': [] if name == 'A' else nonr_snapshot}
        write(out / 'final' / name / 'model_record.json', record)
    request = {'batch_id': BATCH, 'freeze_reason': 'Actual A/B/C evidence and all 30 internal comparisons frozen before one-time external evaluation.',
               'nonR_export': '../formal_nonR_export.csv',
               'old_model': {'model_record': 'A/model_record.json', 'R_predictions': 'A/predictions.csv'},
               'new_model': {'model_record': 'B/model_record.json', 'R_predictions': 'B/predictions.csv'}}
    write(out / 'final/v2_freeze_request.json', request)
    registered = freeze_evaluation(root, out / 'final/v2_freeze_request.json')
    write(out / 'v2_freeze_receipt.json', registered)
    assert read(out / 'final/frozen_three_arms.json') == frozen
    released = reveal_r(root, registered['freeze_id'], out / 'R100_revealed.csv')
    write(out / 'R_reveal_receipt.json', released)
    result = summarize(out, cfg)
    result['freeze_id'] = registered['freeze_id']
    result['external_reveal'] = released['status']
    write(out / 'finalization_receipt.json', result)
    return result


def main():
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--prepare', action='store_true')
    action.add_argument('--finalize', action='store_true')
    action.add_argument('--cpu-tests', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.prepare:
        result = prepare()
    elif args.cpu_tests:
        result = cpu_tests()
    else:
        result = finalize()
    if args.output:
        csv_write(args.output, [{'status': result['status'], 'model_calls_added': 0}], ['status', 'model_calls_added'])
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
