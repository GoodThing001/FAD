"""Independent CPU audit of staged returns; emits no measurement values."""
import csv
import hashlib
import json
import math
from pathlib import Path

from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[2]
RETURN = ROOT / 'data/measurement_returns/v2_20261109'
PREPARED = ROOT / 'data/prepared/fad_2904_v2_20261109'
TAG = 'one_shot_1000_predict_gain_v2_20261031'
checks = {}


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        return reader.fieldnames, list(reader)


def check(name, condition):
    checks[name] = bool(condition)


def main():
    receipt = read_json(RETURN / 'manifest.json')
    source = Path(receipt['source_path'])
    copied = RETURN / receipt['source_copy']
    check('raw_source_copy_byte_equal', source.read_bytes() == copied.read_bytes())
    workbook = load_workbook(source, read_only=True, data_only=True)
    formula_book = load_workbook(source, read_only=True, data_only=False)
    source_sheet = workbook.active
    raw = list(source_sheet.iter_rows(values_only=True))
    columns = list(raw[0])
    records = [dict(zip(columns, row)) for row in raw[1:] if any(value is not None for value in row)]
    check('source_1000_rows', len(records) == 1000)
    check('source_header_mapping', columns == receipt['source_headers'])
    by_sequence = {row['Sequence']: row for row in records}
    check('source_sequence_unique', len(by_sequence) == len(records))
    fields, frozen = read_csv(ROOT / f'data/latest_20261021/pending_candidates_1000_predict_gain_v2_20261031.csv')
    frozen_by_sequence = {row['Sequence']: row for row in frozen}
    r_list = read_json(ROOT / f'reports/{TAG}/main/R100_frozen.json')['rows']
    frozen_r = {row['candidate_id']: row['sequence'] for row in r_list}
    check('source_matches_entire_frozen_v2', set(by_sequence) == set(frozen_by_sequence))
    check('frozen_R_identity', frozen_r == {row['candidate_id']: row['Sequence'] for row in frozen if row['R_external_holdout'] == 'True'})
    common_fields = ['candidate_id', 'Sequence', 'gbsa', 'dock', 'length']
    nonr_fields, nonr = read_csv(RETURN / 'nonR/returned_900.csv')
    sealed_fields, sealed = read_csv(RETURN / 'sealed_R/returned_100.csv')
    check('normalized_column_contract', nonr_fields == sealed_fields == common_fields)
    check('split_counts', len(nonr) == 900 and len(sealed) == 100)
    normalized = nonr + sealed
    check('split_exact_union_no_duplicates', len({row['candidate_id'] for row in normalized}) == 1000 and {row['Sequence'] for row in normalized} == set(by_sequence))
    check('sealed_R_identity_exact', {row['candidate_id']: row['Sequence'] for row in sealed} == frozen_r)
    check('nonR_identity_exact', {row['candidate_id']: row['Sequence'] for row in nonr} == {row['candidate_id']: row['Sequence'] for row in frozen if row['candidate_id'] not in frozen_r})
    check('full_sequence_ID_mapping', all(frozen_by_sequence[row['Sequence']]['candidate_id'] == row['candidate_id'] for row in normalized))
    check('gbsa_exact_source_mapping', all(float(row['gbsa']) == float(by_sequence[row['Sequence']]['r_psp_MMGBSA_dG_Bind']) for row in normalized))
    check('dock_exact_source_mapping', all(float(row['dock']) == float(by_sequence[row['Sequence']]['r_i_docking_score']) for row in normalized))
    check('finite_measurement_values', all(math.isfinite(float(row[field])) for row in normalized for field in ('gbsa', 'dock')))
    check('149nt_ACGU', all(len(row['Sequence']) == 149 and set(row['Sequence']) <= set('ACGU') and int(row['length']) == 149 for row in normalized))
    reference = read_json(ROOT / 'data/latest_20261021/reference.json')
    mutable = {i-1 for i in reference['mutation_positions_1based']}
    check('fixed_scaffold', all(all(base == reference['reference_sequence'][i] for i, base in enumerate(row['Sequence']) if i not in mutable) for row in normalized))
    check('source_length_cache', all(row['LEN'] == len(row['Sequence']) for row in records))
    length_column = columns.index('LEN') + 1
    formula_rows = list(formula_book.active.iter_rows(min_row=2, values_only=True))
    check('source_length_formulas', all(row[length_column - 1] == f'=LEN(C{index})' for index, row in enumerate(formula_rows, 2)))
    _, identity = read_csv(RETURN / 'identity_map.csv')
    check('identity_map_count_and_uniqueness', len(identity) == 1000 and len({row['candidate_id'] for row in identity}) == 1000)
    check('identity_map_source_row_and_role', all(int(row['excel_row']) >= 2 and records[int(row['excel_row']) - 2]['Sequence'] == row['Sequence'] and str(records[int(row['excel_row']) - 2]['源文件']) == row['source_file'] and frozen_by_sequence[row['Sequence']]['candidate_id'] == row['candidate_id'] and row['role'] == ('R_EXTERNAL_HOLDOUT' if row['candidate_id'] in frozen_r else 'NONR_TRAINING_CANDIDATE') for row in identity))
    base_fields, base = read_csv(ROOT / 'data/latest_20261021/dataset.csv')
    combined_fields, combined = read_csv(PREPARED / 'dataset.csv')
    check('prepared_2904_column_contract', len(combined) == 2904 and base_fields == combined_fields == common_fields)
    check('original_2004_exact_prefix', combined[:len(base)] == base and len(base) == 2004)
    check('new_900_exact_suffix', combined[len(base):] == nonr)
    check('prepared_unique_sequences_and_ids', len({row['Sequence'] for row in combined}) == 2904 and len({row['candidate_id'] for row in combined}) == 2904)
    check('R_excluded_from_prepared_training', not set(frozen_r) & {row['candidate_id'] for row in combined} and not set(frozen_r.values()) & {row['Sequence'] for row in combined})
    check('base_and_new_disjoint', not set(by_sequence) & {row['Sequence'] for row in base})
    active = read_json(ROOT / 'data/active_dataset.json')
    check('active_pointer_remains_D0', active['dataset_id'] == 'fad_latest_20261021' and active['path'] == 'data/latest_20261021/dataset.csv')
    _, registry = read_csv(ROOT / 'data/registry.csv')
    entry = next(row for row in registry if row['dataset_id'] == 'fad_latest_20261021')
    actual_base_hash = hashlib.sha256((ROOT / active['path']).read_bytes()).hexdigest().upper()
    check('base_matches_existing_registered_digest', actual_base_hash == active['sha256'].upper() == entry['sha256'].upper())
    cp = ROOT / f'runs/{TAG}/checkpoints'
    binding = read_json(cp / 'protocol_binding.json')
    check('formal_protocol_remains_unbound', binding['revision'] == 0 and binding['protocol_id'] == 'PENDING_PROTOCOL' and binding['approved_protocols'] == [] and binding['protocol_specification'] is None and binding['run_marker'] == 'PARKED')
    state = read_json(cp / 'label_returns_v2/state.json')
    check('formal_return_state_still_empty', state['received_total'] == state['nonR_received'] == state['R_sealed_received'] == state['receipt_sequence'] == 0 and state['pending_total'] == 1000 and state['protocol_id'] == 'PENDING_PROTOCOL')
    check('formal_R_never_revealed_or_models_frozen', not (cp / 'label_returns_v2/R_revealed.json').exists() and not (cp / 'label_returns_v2/evaluation_freeze.json').exists())
    check('original_batch_still_parked', (cp.parent / 'PARKED').exists() and not (cp.parent / 'DONE').exists())
    prepared_manifest = read_json(PREPARED / 'manifest.json')
    check('staging_and_training_approval_status', receipt['status'] == 'STAGED_AWAITING_EXPERIMENT_APPROVAL' and prepared_manifest['status'] == 'INACTIVE_AWAITING_EXPERIMENT_APPROVAL' and not receipt['training_allowed_now'] and not prepared_manifest['training_allowed_now'] and not receipt['formal_intake_completed'])
    check('compatibility_confirmation_preserved', receipt['compatibility']['status'] == 'USER_CONFIRMED_SAME_AS_FAD_LATEST_20261021' and receipt['compatibility']['confirmation'] == '是的 沿用之前的数据集')
    workbook.close()
    formula_book.close()
    report = {'status': 'PASS' if all(checks.values()) else 'FAIL', 'checks': checks,
              'checks_total': len(checks), 'failures': [name for name, passed in checks.items() if not passed],
              'source_rows': 1000, 'nonR_rows': 900, 'sealed_R_rows': 100, 'prepared_training_rows': 2904,
              'R_values_or_statistics_published': False, 'R_reveal_command_executed': False,
              'model_calls_added': 0, 'formal_intake_executed': False,
              'scope': 'Independent direct source-cell and frozen-identity comparison; no staging validation functions imported.'}
    (Path(__file__).parent / 'independent_audit.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False))
    return 0 if report['status'] == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
