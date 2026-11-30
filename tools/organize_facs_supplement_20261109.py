"""Preserve supplementary measurements and stage unique non-R sequences."""
import csv
import json
import math
import shutil
from pathlib import Path

from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path('D:/xwechat_files/wxid_oc640zlokypg22_2d51/msg/file/2026-11/facs-gbsa.xlsx')
OUT = ROOT / 'data/measurement_returns/facs_supplement_20261109'
PREPARED = ROOT / 'data/prepared/fad_3283_v2_facs_20261109'
FIELDS = ['candidate_id', 'Sequence', 'gbsa', 'dock', 'length']


def read_csv(path):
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
    assert not OUT.exists() and not PREPARED.exists(), 'Supplement already staged.'
    frozen_paths = [ROOT / p for p in (
        'data/active_dataset.json', 'data/registry.csv', 'data/latest_20261021/dataset.csv',
        'data/latest_20261021/pending_candidates_1000_predict_gain_v2_20261031.csv',
        'data/prepared/fad_2904_v2_20261109/dataset.csv',
        'runs/one_shot_1000_predict_gain_v2_20261031/checkpoints/protocol_binding.json')]
    before = {p: p.read_bytes() for p in frozen_paths}
    d0 = read_csv(ROOT / 'data/latest_20261021/dataset.csv')
    v2 = read_csv(ROOT / 'data/latest_20261021/pending_candidates_1000_predict_gain_v2_20261031.csv')
    base = read_csv(ROOT / 'data/prepared/fad_2904_v2_20261109/dataset.csv')
    old = {r['Sequence']: r for r in d0}
    v2_by_seq = {r['Sequence']: r for r in v2}
    r_sequences = {r['Sequence'] for r in v2 if r['R_external_holdout'] == 'True'}
    ref = json.loads((ROOT / 'data/latest_20261021/reference.json').read_text(encoding='utf-8'))['reference_sequence']
    sites = {115, 116, 117, 118, 119, 133, 134, 135, 136, 137, 138, 139}
    wb = load_workbook(SOURCE, read_only=True, data_only=False)
    cache = load_workbook(SOURCE, read_only=True, data_only=True)
    raw = list(wb.active.iter_rows(values_only=True))
    cached = list(cache.active.iter_rows(values_only=True))
    assert wb.sheetnames == ['Sheet1'] and raw[0] == ('源文件夹', 'r_psp_MMGBSA_dG_Bind', '1-149', 'len')
    assert len(raw) == len(cached) == 385
    seen = {}
    unique = []
    records = []
    for row_number, (row, saved) in enumerate(zip(raw[1:], cached[1:]), 2):
        source_folder, gbsa, seq, length = row
        assert isinstance(seq, str) and len(seq) == 149 and set(seq) <= set('ACGU')
        assert all(a == b for i, (a, b) in enumerate(zip(seq, ref), 1) if i not in sites)
        assert isinstance(gbsa, (int, float)) and not isinstance(gbsa, bool) and math.isfinite(gbsa)
        assert length == f'=LEN(C{row_number})' and saved[3] == 149
        assert seq not in v2_by_seq, 'Retain any v2/R overlap separately before processing.'
        if seq in old:
            assert float(old[seq]['gbsa']) == float(gbsa), 'Repeated existing label requires separate review.'
            cid = old[seq]['candidate_id']
            decision = 'DUPLICATE_D0_IDENTICAL_GBSA'
            kept_row = ''
        elif seq in seen:
            first = seen[seq]
            assert first['gbsa'] == gbsa, 'Conflicting repeated measurement requires separate review.'
            cid = first['candidate_id']
            decision = 'DUPLICATE_SUPPLEMENT_IDENTICAL_GBSA'
            kept_row = first['excel_row']
        else:
            cid = f'facs20261109_{row_number - 1:04d}'
            decision = 'KEEP_NEW_UNIQUE'
            kept_row = row_number
            unique.append(dict(candidate_id=cid, Sequence=seq, gbsa=gbsa, dock='', length=149))
        record = dict(excel_row=row_number, source_folder=source_folder, candidate_id=cid,
                      Sequence=seq, gbsa=gbsa, length=149, decision=decision, retained_excel_row=kept_row)
        records.append(record)
        seen.setdefault(seq, record)
    wb.close()
    cache.close()
    assert len(records) == 384 and len(seen) == 380 and len(unique) == 379
    merged = base + unique
    assert len(merged) == len({r['Sequence'] for r in merged}) == len({r['candidate_id'] for r in merged}) == 3283
    assert not r_sequences.intersection(r['Sequence'] for r in merged)
    copied = OUT / 'source/facs-gbsa.xlsx'
    copied.parent.mkdir(parents=True)
    shutil.copyfile(SOURCE, copied)
    assert copied.read_bytes() == SOURCE.read_bytes()
    write_csv(OUT / 'new_unique_379.csv', unique, FIELDS)
    write_csv(OUT / 'measurement_records_384.csv', records, list(records[0]))
    excluded = [r for r in records if r['decision'] != 'KEEP_NEW_UNIQUE']
    write_csv(OUT / 'excluded_duplicates_5.csv', excluded, list(records[0]))
    write_csv(PREPARED / 'dataset.csv', merged, FIELDS)
    manifest = {
        'date': '2026-11-09', 'dataset_id': 'facs_supplement_20261109',
        'status': 'STAGED_AWAITING_EXPERIMENT_APPROVAL', 'source_path': str(SOURCE),
        'source_headers': list(raw[0]), 'user_described_rows': 383, 'actual_nonempty_rows': 384,
        'unique_sequences_in_source': 380, 'extra_duplicate_rows_within_source': 4,
        'duplicate_D0_rows': 1, 'duplicate_v2_rows': 0, 'duplicate_R_rows': 0,
        'new_unique_rows': 379, 'excluded_rows': 5, 'conflicting_duplicate_labels': 0,
        'dedup_rule': 'Full sequence identity; retain first identical supplementary record; retain original D0 label for D0 overlap. Preserve every source record.',
        'numeric_identity_scaffold_check': 'PASS', 'sequence_length': 149,
        'field_mapping': {'r_psp_MMGBSA_dG_Bind': 'gbsa', '1-149': 'Sequence', 'len': 'length'},
        'dock': 'Not supplied; empty, never zero-filled.',
        'compatibility': {'status': 'USER_CONFIRMED_SAME_AS_FAD_LATEST_20261021',
                          'confirmation': '是，完全沿用', 'date': '2026-11-09',
                          'scope': 'Same MMGBSA calculation workflow, units and aggregation as original 2004 rows.'},
        'measurement_QC_document': None, 'selection_provenance': 'User supplied supplementary set; selection mechanism not provided.',
        'formal_intake_completed': False, 'training_allowed_now': False,
        'active_dataset_changed': False, 'R_labels_read': False, 'model_calls_added': 0,
    }
    write_json(OUT / 'manifest.json', manifest)
    write_json(PREPARED / 'manifest.json', {
        'dataset_id': 'fad_3283_v2_facs_20261109_prepared', 'status': 'INACTIVE_AWAITING_EXPERIMENT_APPROVAL',
        'rows': 3283, 'columns': FIELDS, 'base_rows': 2004, 'v2_nonR_rows': 900, 'supplement_rows': 379,
        'parent_dataset': 'data/prepared/fad_2904_v2_20261109/dataset.csv',
        'supplement': 'data/measurement_returns/facs_supplement_20261109/new_unique_379.csv',
        'R_excluded': 100, 'training_allowed_now': False, 'target': 'gbsa',
    })
    assert all(p.read_bytes() == content for p, content in before.items())
    print(json.dumps({k: manifest[k] for k in ('actual_nonempty_rows', 'unique_sequences_in_source',
          'extra_duplicate_rows_within_source', 'duplicate_D0_rows', 'duplicate_v2_rows', 'new_unique_rows', 'model_calls_added')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
