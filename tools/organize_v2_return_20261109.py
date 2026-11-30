"""Stage returned v2 measurements and prepare an inactive non-R training table."""
from pathlib import Path
import csv
import hashlib
import json
import math
import shutil

from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path('D:/xwechat_files/wxid_oc640zlokypg22_2d51/msg/file/2026-11/待测数据.xlsx')
RETURN = ROOT / 'data/measurement_returns/v2_20261109'
PREPARED = ROOT / 'data/prepared/fad_2904_v2_20261109'
FIELDS = ['candidate_id', 'Sequence', 'gbsa', 'dock', 'length']
TAG = 'one_shot_1000_predict_gain_v2_20261031'


def table(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def main():
    assert not RETURN.exists() and not PREPARED.exists(), 'Use the saved receipt for an existing return.'
    active_bytes = (ROOT / 'data/active_dataset.json').read_bytes()
    active = json.loads(active_bytes)
    old_path = ROOT / active['path']
    old_bytes = old_path.read_bytes()
    registered = next(r for r in table(ROOT / 'data/registry.csv') if r['dataset_id'] == active['dataset_id'])
    assert hashlib.sha256(old_bytes).hexdigest().upper() == active['sha256'] == registered['sha256']
    old = table(old_path)
    frozen = table(ROOT / 'data/latest_20261021/pending_candidates_1000_predict_gain_v2_20261031.csv')
    frozen_r = json.loads((ROOT / f'reports/{TAG}/main/R100_frozen.json').read_text(encoding='utf-8'))['rows']
    by_sequence = {r['Sequence']: r for r in frozen}
    r_ids = {r['candidate_id'] for r in frozen_r}
    assert len(frozen) == len(by_sequence) == 1000 and len(r_ids) == 100
    assert {r['candidate_id']: r['sequence'] for r in frozen_r} == {
        r['candidate_id']: r['Sequence'] for r in frozen if r['R_external_holdout'] == 'True'}
    reference = json.loads((ROOT / 'data/latest_20261021/reference.json').read_text(encoding='utf-8'))['reference_sequence']
    mutable = {115, 116, 117, 118, 119, 133, 134, 135, 136, 137, 138, 139}
    wb = load_workbook(SOURCE, read_only=True, data_only=False)
    cached = load_workbook(SOURCE, read_only=True, data_only=True)
    assert wb.sheetnames == ['Sheet1']
    raw = list(wb.active.iter_rows(values_only=True))
    cache = list(cached.active.iter_rows(values_only=True))
    assert raw[0] == ('源文件', 'r_i_docking_score', 'Sequence', 'LEN', 'r_psp_MMGBSA_dG_Bind')
    assert len(raw) == len(cache) == 1001
    returned = {}
    mapping = []
    for excel_row, (row, saved) in enumerate(zip(raw[1:], cache[1:]), 2):
        source_name, dock, seq, length, gbsa = row
        assert isinstance(seq, str) and seq in by_sequence and seq not in returned
        assert len(seq) == 149 and set(seq) <= set('ACGU')
        assert all(a == b for pos, (a, b) in enumerate(zip(seq, reference), 1) if pos not in mutable)
        assert length == f'=LEN(C{excel_row})' and saved[3] == 149
        assert all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in (dock, gbsa))
        identity = by_sequence[seq]
        returned[seq] = dict(candidate_id=identity['candidate_id'], Sequence=seq, gbsa=gbsa, dock=dock, length=149)
        mapping.append(dict(excel_row=excel_row, source_file=source_name, candidate_id=identity['candidate_id'],
                            Sequence=seq, role='R_EXTERNAL_HOLDOUT' if identity['candidate_id'] in r_ids else 'NONR_TRAINING_CANDIDATE'))
    wb.close()
    cached.close()
    assert set(returned) == set(by_sequence)
    assert not set(returned).intersection(r['Sequence'] for r in old)
    nonr = [returned[r['Sequence']] for r in frozen if r['candidate_id'] not in r_ids]
    sealed = [returned[r['Sequence']] for r in frozen if r['candidate_id'] in r_ids]
    assert len(nonr) == 900 and len(sealed) == 100
    merged = old + nonr
    assert len(merged) == len({r['Sequence'] for r in merged}) == len({r['candidate_id'] for r in merged}) == 2904
    assert not r_ids.intersection(r['candidate_id'] for r in merged)
    source_copy = RETURN / 'restricted_source/待测数据.xlsx'
    source_copy.parent.mkdir(parents=True)
    shutil.copyfile(SOURCE, source_copy)
    assert source_copy.read_bytes() == SOURCE.read_bytes()
    write_csv(RETURN / 'nonR/returned_900.csv', nonr, FIELDS)
    write_csv(RETURN / 'sealed_R/returned_100.csv', sealed, FIELDS)
    write_csv(RETURN / 'identity_map.csv', mapping, list(mapping[0]))
    write_csv(PREPARED / 'dataset.csv', merged, FIELDS)
    manifest = {
        'date': '2026-11-09', 'batch_id': TAG, 'status': 'STAGED_AWAITING_EXPERIMENT_APPROVAL',
        'source_path': str(SOURCE), 'source_copy': 'restricted_source/待测数据.xlsx',
        'source_headers': list(raw[0]),
        'field_mapping': {'r_psp_MMGBSA_dG_Bind': 'gbsa', 'r_i_docking_score': 'dock', 'Sequence': 'Sequence', 'LEN': 'length'},
        'source_rows': 1000, 'unique_sequences': 1000, 'matched_frozen_candidates': 1000,
        'missing_candidates': 0, 'unknown_candidates': 0, 'duplicate_candidates': 0, 'overlap_D0': 0,
        'rows_with_finite_gbsa': 1000, 'sequence_length': 149, 'scaffold_check': 'PASS',
        'length_handling': 'All LEN(Crow) formulas and cached values agree with independently computed length 149.',
        'nonR_rows': 900, 'R_sealed_rows': 100, 'base_rows': 2004, 'prepared_training_rows': 2904,
        'compatibility': {'status': 'USER_CONFIRMED_SAME_AS_FAD_LATEST_20261021',
                          'confirmation': '是的 沿用之前的数据集', 'date': '2026-11-09',
                          'scope': 'Same MMGBSA calculation workflow, units and aggregation as original 2004 rows.'},
        'numeric_and_identity_QC': 'PASS', 'measurement_QC_document': None,
        'formal_intake_completed': False, 'protocol_binding': 'PENDING_PROTOCOL',
        'formal_protocol_note': 'The existing batch binding is unchanged. User compatibility confirmation is retained for the approved intake step.',
        'training_allowed_now': False, 'R_labels_revealed': False, 'R_statistics_published': False,
        'model_calls_added': 0, 'active_dataset_changed': False,
        'fields_excluded_from_model_inputs': ['gbsa', 'dock', 'source_file', 'length'],
    }
    write_json(RETURN / 'manifest.json', manifest)
    write_json(PREPARED / 'manifest.json', {
        'dataset_id': 'fad_2904_v2_20261109_prepared', 'status': 'INACTIVE_AWAITING_EXPERIMENT_APPROVAL',
        'rows': 2904, 'columns': FIELDS, 'base_dataset': active['path'],
        'new_nonR': 'data/measurement_returns/v2_20261109/nonR/returned_900.csv',
        'R_excluded': 100, 'training_allowed_now': False, 'target': 'gbsa',
        'source_receipt': 'data/measurement_returns/v2_20261109/manifest.json',
    })
    assert (ROOT / 'data/active_dataset.json').read_bytes() == active_bytes
    assert old_path.read_bytes() == old_bytes
    print(json.dumps({k: manifest[k] for k in ('status', 'source_rows', 'matched_frozen_candidates',
          'nonR_rows', 'R_sealed_rows', 'prepared_training_rows', 'model_calls_added', 'active_dataset_changed')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
