"""Independent source-cell audit of the supplementary measurement preparation."""
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'evidence/facs_supplement_20261109'
SUP = ROOT / 'data/measurement_returns/facs_supplement_20261109'
TAG = 'one_shot_1000_predict_gain_v2_20261031'
FIELDS = ['candidate_id', 'Sequence', 'gbsa', 'dock', 'length']


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        return reader.fieldnames, list(reader)


def main():
    checks = {}

    def check(name, condition):
        checks[name] = bool(condition)

    source = Path('D:/xwechat_files/wxid_oc640zlokypg22_2d51/msg/file/2026-11/facs-gbsa.xlsx')
    copied = SUP / 'source/facs-gbsa.xlsx'
    check('source_copy_exact_bytes', source.read_bytes() == copied.read_bytes())
    wb = load_workbook(source, read_only=True, data_only=False)
    cached = load_workbook(source, read_only=True, data_only=True)
    check('one_source_sheet', wb.sheetnames == ['Sheet1'])
    raw = list(wb.active.iter_rows(values_only=True))
    cache = list(cached.active.iter_rows(values_only=True))
    check('source_headers', raw[0] == ('源文件夹', 'r_psp_MMGBSA_dG_Bind', '1-149', 'len'))
    check('source_has_384_nonempty_records', len(raw) == 385 and all(any(v is not None for v in r) for r in raw[1:]))
    source_rows = [(i, row) for i, row in enumerate(raw[1:], 2)]
    sequences = [r[2] for _, r in source_rows]
    counts = Counter(sequences)
    check('source_380_unique_sequences', len(counts) == 380)
    check('four_within_source_duplicate_pairs', sorted(counts.values()) == [1] * 376 + [2] * 4)
    check('all_measurements_finite', all(isinstance(r[1], (int, float)) and not isinstance(r[1], bool) and math.isfinite(r[1]) for _, r in source_rows))
    check('source_LEN_formulas_and_cache', all(r[3] == f'=LEN(C{i})' and cache[i - 1][3] == len(r[2]) == 149 for i, r in source_rows))
    wb.close()
    cached.close()

    _, old = read_csv(ROOT / 'data/latest_20261021/dataset.csv')
    _, frozen_v2 = read_csv(ROOT / 'data/latest_20261021/pending_candidates_1000_predict_gain_v2_20261031.csv')
    old_by_seq = {r['Sequence']: r for r in old}
    v2_sequences = {r['Sequence'] for r in frozen_v2}
    r_records = read_json(ROOT / f'reports/{TAG}/main/R100_frozen.json')['rows']
    r_sequences = {r['sequence'] for r in r_records}
    r_ids = {r['candidate_id'] for r in r_records}
    check('one_original_overlap', len(set(sequences) & set(old_by_seq)) == 1)
    check('original_overlap_is_reference', {old_by_seq[s]['candidate_id'] for s in set(sequences) & set(old_by_seq)} == {'new20261021_0001'})
    check('no_v2_overlap', not set(sequences) & v2_sequences)
    check('no_R100_overlap', not set(sequences) & r_sequences)
    check('frozen_R_identity', len(r_records) == len(r_ids) == len(r_sequences) == 100 and
          {r['candidate_id']: r['sequence'] for r in r_records} ==
          {r['candidate_id']: r['Sequence'] for r in frozen_v2 if r['R_external_holdout'] == 'True'})

    expected_new = []
    expected_lineage = []
    first = {}
    duplicate_values_match = True
    for excel_row, (folder, gbsa, sequence, _) in source_rows:
        retained = ''
        if sequence in old_by_seq:
            candidate_id = old_by_seq[sequence]['candidate_id']
            decision = 'DUPLICATE_D0_IDENTICAL_GBSA'
            duplicate_values_match &= gbsa == float(old_by_seq[sequence]['gbsa'])
        elif sequence in first:
            candidate_id, retained, prior_value = first[sequence]
            decision = 'DUPLICATE_SUPPLEMENT_IDENTICAL_GBSA'
            duplicate_values_match &= gbsa == prior_value
        else:
            candidate_id = f'facs20261109_{excel_row - 1:04d}'
            retained = str(excel_row)
            decision = 'KEEP_NEW_UNIQUE'
            first[sequence] = candidate_id, retained, gbsa
            expected_new.append(dict(candidate_id=candidate_id, Sequence=sequence, gbsa=str(gbsa), dock='', length='149'))
        expected_lineage.append(dict(excel_row=str(excel_row), source_folder=str(folder), candidate_id=candidate_id,
                                     Sequence=sequence, gbsa=str(gbsa), length='149', decision=decision,
                                     retained_excel_row=retained))
    check('all_repeated_labels_identical', duplicate_values_match)
    new_fields, new = read_csv(SUP / 'new_unique_379.csv')
    check('new_column_contract', new_fields == FIELDS)
    check('new_379_source_values_and_first_occurrence_IDs', new == expected_new and len(new) == 379)
    check('missing_dock_preserved_blank', all(r['dock'] == '' for r in new))
    _, lineage = read_csv(SUP / 'measurement_records_384.csv')
    _, excluded = read_csv(SUP / 'excluded_duplicates_5.csv')
    check('all_384_records_have_exact_source_lineage', lineage == expected_lineage)
    check('excluded_five_exact_records', excluded == [r for r in expected_lineage if r['decision'] != 'KEEP_NEW_UNIQUE'] and len(excluded) == 5)

    _, parent = read_csv(ROOT / 'data/prepared/fad_2904_v2_20261109/dataset.csv')
    merged_fields, merged = read_csv(ROOT / 'data/prepared/fad_3283_v2_facs_20261109/dataset.csv')
    check('prepared_3283_contract', merged_fields == FIELDS and len(merged) == 3283)
    check('original_2004_exact_prefix', len(old) == 2004 and parent[:2004] == old and merged[:2004] == old)
    check('parent_2904_exact_prefix', len(parent) == 2904 and merged[:2904] == parent)
    check('supplement_379_exact_suffix', merged[2904:] == new)
    check('prepared_sequences_and_IDs_unique', len({r['Sequence'] for r in merged}) == len({r['candidate_id'] for r in merged}) == 3283)
    check('R100_excluded_from_prepared', not r_sequences & {r['Sequence'] for r in merged} and not r_ids & {r['candidate_id'] for r in merged})
    reference = read_json(ROOT / 'data/latest_20261021/reference.json')['reference_sequence']
    mutable = {115, 116, 117, 118, 119, 133, 134, 135, 136, 137, 138, 139}
    check('149nt_ACGU', all(len(r['Sequence']) == 149 and set(r['Sequence']) <= set('ACGU') and r['length'] == '149' for r in merged))
    check('fixed_scaffold', all(all(base == reference[i - 1] for i, base in enumerate(r['Sequence'], 1) if i not in mutable) for r in merged))

    active = read_json(ROOT / 'data/active_dataset.json')
    _, registry = read_csv(ROOT / 'data/registry.csv')
    registry_d0 = next(r for r in registry if r['dataset_id'] == 'fad_latest_20261021')
    check('active_D0_unchanged', active['dataset_id'] == 'fad_latest_20261021' and active['path'] == 'data/latest_20261021/dataset.csv')
    check('D0_matches_registered_digest', hashlib.sha256((ROOT / active['path']).read_bytes()).hexdigest().upper() == active['sha256'] == registry_d0['sha256'])
    check('frozen_v2_CSV_unchanged', (ROOT / 'data/latest_20261021/pending_candidates_1000_predict_gain_v2_20261031.csv').read_bytes() == (ROOT / f'reports/{TAG}/main/candidates_1000.csv').read_bytes())
    cp = ROOT / f'runs/{TAG}/checkpoints'
    binding = read_json(cp / 'protocol_binding.json')
    state = read_json(cp / 'label_returns_v2/state.json')
    check('formal_protocol_unbound', binding['protocol_id'] == 'PENDING_PROTOCOL' and binding['approved_protocols'] == [])
    check('formal_intake_not_performed', state['received_total'] == 0)
    check('batch_PARKED', (ROOT / f'runs/{TAG}/PARKED').exists())
    check('R_not_revealed', not (cp / 'label_returns_v2/R_revealed.json').exists() and not (cp / 'label_returns_v2/evaluation_freeze.json').exists())
    receipt = read_json(SUP / 'manifest.json')
    prepared = read_json(ROOT / 'data/prepared/fad_3283_v2_facs_20261109/manifest.json')
    check('supplement_receipt_matches_source_counts', all(receipt[k] == value for k, value in {
        'actual_nonempty_rows': 384, 'unique_sequences_in_source': 380, 'extra_duplicate_rows_within_source': 4,
        'duplicate_D0_rows': 1, 'duplicate_v2_rows': 0, 'duplicate_R_rows': 0,
        'new_unique_rows': 379, 'excluded_rows': 5, 'conflicting_duplicate_labels': 0}.items()))
    check('compatibility_confirmation_preserved', receipt['compatibility']['status'] == 'USER_CONFIRMED_SAME_AS_FAD_LATEST_20261021')
    check('staging_requires_experiment_approval', not receipt['formal_intake_completed'] and not receipt['training_allowed_now'] and not prepared['training_allowed_now'] and prepared['rows'] == 3283)
    failures = [name for name, ok in checks.items() if not ok]
    result = dict(status='PASS' if not failures else 'FAIL', checks=checks, checks_total=len(checks), failures=failures,
                  source_rows=384, unique_source_sequences=380, new_unique_rows=379, prepared_training_rows=3283,
                  model_calls_added=0, R_label_sources_read=False, scope='Independent direct source-cell, lineage, frozen identity and dataset comparison.')
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'independent_audit.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: result[k] for k in ('status', 'checks_total', 'failures', 'source_rows', 'new_unique_rows', 'prepared_training_rows', 'R_label_sources_read')}))
    if failures:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
