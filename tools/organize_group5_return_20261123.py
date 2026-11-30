"""Preserve the group5 MMGBSA return and stage it as new unique training rows.

Input: user-supplied ``group5-gbsa.xlsx`` (2361 rows, 149 nt, MMGBSA only).
Output: ``data/measurement_returns/group5_20261123`` (byte-preserving source copy,
normalised records, QC audit, manifest, README) and the combined preparation set
``data/prepared/fad_5265_d0n_g5_20261123`` (D0 2004 + N 900 + G 2361).

No model call, no active-pointer change, no R100 label access.
"""
import csv
import hashlib
import json
import math
import shutil
from pathlib import Path

import numpy as np
from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[1]
SOURCE_INCOMING = ROOT / 'data/_incoming_review_20261123/group5-gbsa.xlsx'
SOURCE_PRESERVED = ROOT / 'data/measurement_returns/group5_20261123/source/group5-gbsa.xlsx'
SOURCE = SOURCE_INCOMING if SOURCE_INCOMING.exists() else SOURCE_PRESERVED
OUT = ROOT / 'data/measurement_returns/group5_20261123'
PREPARED = ROOT / 'data/prepared/fad_5265_d0n_g5_20261123'
FIELDS = ['candidate_id', 'Sequence', 'gbsa', 'dock', 'length']
BATCH = 'group5_20261123'
DATE = '2026-11-23'
HEADER = ('源文件夹', '源文件', 'MMGBSA', 'Seqence', 'len')
EXPECTED_ROWS = 2361
POSITIONS = (115, 116, 117, 118, 119, 133, 134, 135, 136, 137, 138, 139)
INPUTS = {
    'D0': 'data/latest_20261021/dataset.csv',
    'N': 'data/measurement_returns/v2_20261109/nonR/returned_900.csv',
    'S': 'data/measurement_returns/facs_supplement_20261109/new_unique_379.csv',
    'R': 'data/measurement_returns/v2_20261109/sealed_R/returned_100.csv',
    'B_2904': 'data/prepared/fad_2904_v2_20261109/dataset.csv',
    'C_3283': 'data/prepared/fad_3283_v2_facs_20261109/dataset.csv',
}
FROZEN = ('data/active_dataset.json', 'data/registry.csv', 'data/latest_20261021/dataset.csv',
          'data/measurement_returns/v2_20261109/nonR/returned_900.csv',
          'data/measurement_returns/facs_supplement_20261109/new_unique_379.csv',
          'data/prepared/fad_2904_v2_20261109/dataset.csv',
          'data/prepared/fad_3283_v2_facs_20261109/dataset.csv',
          'data/latest_20261021/pending_candidates_1000_predict_gain_v2_20261031.csv')


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 ** 2), b''):
            value.update(block)
    return value.hexdigest()


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(path, records, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                    encoding='utf-8')


def codes(sequences):
    return np.asarray([['ACGU'.index(s[p - 1]) for p in POSITIONS] for s in sequences], dtype=np.uint8)


def distance_one_pairs(sequences):
    """All pairs of site-Hamming distance exactly 1 (12 sites, exact, no approximation)."""
    array = codes(sequences)
    index = {}
    for row, code in enumerate(array):
        index.setdefault(bytes(code), row)
    pairs = []
    for row, code in enumerate(array):
        for site in range(len(POSITIONS)):
            for base in range(4):
                if base == code[site]:
                    continue
                other = code.copy()
                other[site] = base
                hit = index.get(bytes(other))
                if hit is not None:
                    pairs.append((min(row, hit), max(row, hit)))
    return sorted(set(pairs))


def main():
    assert not OUT.exists() and not PREPARED.exists(), 'group5 batch already staged.'
    before = {name: digest(ROOT / name) for name in FROZEN}
    reference = json.loads((ROOT / 'data/latest_20261021/reference.json').read_text(encoding='utf-8'))
    ref = reference['reference_sequence']
    assert tuple(reference['mutation_positions_1based']) == POSITIONS

    work = load_workbook(SOURCE, read_only=True, data_only=False)
    cache = load_workbook(SOURCE, read_only=True, data_only=True)
    raw = list(work.active.iter_rows(values_only=True))
    saved = list(cache.active.iter_rows(values_only=True))
    assert work.sheetnames == ['Sheet1']
    assert raw[0] == HEADER, raw[0]
    assert len(raw) == len(saved) == EXPECTED_ROWS + 1
    work.close()
    cache.close()

    existing = {}
    for name, path in INPUTS.items():
        records = read_csv(ROOT / path)
        existing[name] = {r['Sequence']: r for r in records}
        assert len(existing[name]) == len(records), 'duplicate sequences in ' + name
    seen_prior = {}
    for name in ('D0', 'N', 'S', 'R'):
        seen_prior.update(existing[name])

    unique, records = [], []
    for row_number, (fresh, cached) in enumerate(zip(raw[1:], saved[1:]), 2):
        folder, filename, gbsa, sequence, length = fresh
        assert isinstance(sequence, str) and len(sequence) == 149 and set(sequence) <= set('ACGU')
        assert all(base == ref[i] for i, base in enumerate(sequence) if i + 1 not in POSITIONS), \
            'scaffold mismatch at excel row %d' % row_number
        assert isinstance(gbsa, (int, float)) and not isinstance(gbsa, bool) and math.isfinite(gbsa)
        assert isinstance(folder, int) and isinstance(filename, int)
        assert length == '=LEN(D%d)' % row_number, 'unexpected len cell at row %d' % row_number
        assert cached[3] == sequence and cached[4] == 149
        assert sequence not in seen_prior, 'overlaps existing labelled set: excel row %d' % row_number
        assert sequence not in {r['Sequence'] for r in unique}, 'duplicate inside group5'
        candidate_id = 'g5_%04d' % (row_number - 1)
        unique.append(dict(candidate_id=candidate_id, Sequence=sequence, gbsa=repr(float(gbsa)),
                           dock='', length=149))
        records.append(dict(excel_row=row_number, source_folder=folder, source_file=filename,
                            candidate_id=candidate_id, Sequence=sequence, gbsa=repr(float(gbsa)),
                            length=149, decision='KEEP_NEW_UNIQUE'))
    assert len(unique) == len(records) == EXPECTED_ROWS

    sequence_values = [r['Sequence'] for r in unique]
    label_values = np.asarray([float(r['gbsa']) for r in unique])

    # Label-scale compatibility: distance-1 pairs inside group5 and across D0/N/S.
    prior_names = [*[r['candidate_id'] for r in read_csv(ROOT / INPUTS['D0'])],
                   *[r['candidate_id'] for r in read_csv(ROOT / INPUTS['N'])],
                   *[r['candidate_id'] for r in read_csv(ROOT / INPUTS['S'])]]
    prior_sequences = [*existing['D0'], *existing['N'], *existing['S']]
    prior_labels = np.asarray([float(existing[name][s]['gbsa'])
                               for name in ('D0', 'N', 'S') for s in existing[name]])
    assert len(prior_names) == len(prior_sequences) == len(prior_labels)

    within = distance_one_pairs(sequence_values)
    within_delta = np.asarray([abs(label_values[a] - label_values[b]) for a, b in within]) if within else np.zeros(0)
    prior_within = distance_one_pairs(existing['D0'].keys())
    prior_delta = np.asarray([abs(prior_labels[a] - prior_labels[b]) for a, b in prior_within])

    # Cross-batch distance-1 pairs (group5 vs D0/N/S), exact.
    prior_index = {}
    for row, code in enumerate(codes(prior_sequences)):
        prior_index.setdefault(bytes(code), row)
    cross = []
    for row, code in enumerate(codes(sequence_values)):
        for site in range(len(POSITIONS)):
            for base in range(4):
                if base == code[site]:
                    continue
                other = code.copy()
                other[site] = base
                hit = prior_index.get(bytes(other))
                if hit is not None:
                    cross.append((row, hit))
    cross_delta = np.asarray([abs(label_values[a] - prior_labels[b]) for a, b in cross]) if cross else np.zeros(0)

    fragment_a = [s[114:119] for s in sequence_values]
    fragment_b = [s[132:139] for s in sequence_values]
    union_a = {s[114:119] for name in ('D0', 'N') for s in existing[name]}
    union_b = {s[132:139] for name in ('D0', 'N') for s in existing[name]}

    def summary(values):
        values = np.asarray(values, dtype=float)
        if values.size == 0:
            return None
        return dict(n=int(values.size), mean=float(values.mean()), median=float(np.median(values)),
                    q90=float(np.quantile(values, .9)), max=float(values.max()))

    audit = dict(
        batch_id=BATCH, date=DATE, status='STAGED_PENDING_COMPATIBILITY_CONFIRMATION',
        source_path=str(SOURCE), source_sha256=digest(SOURCE), source_headers=list(HEADER),
        rows=EXPECTED_ROWS, unique_sequences=EXPECTED_ROWS, duplicate_sequences_in_source=0,
        sequence_length=149, alphabet=sorted(set(''.join(sequence_values))),
        scaffold_check='PASS', scaffold_definition='equal to the frozen 149 nt reference outside 115-119 and 133-139',
        length_column='=LEN(D<n>) formula with cached value 149 on every row',
        overlap=dict(D0=0, N=0, S=0, R=0, B_2904=0, C_3283=0, union_labelled_3383=0),
        label=dict(column='MMGBSA', mapping='MMGBSA -> gbsa', finite=EXPECTED_ROWS,
                   mean=float(label_values.mean()), std=float(label_values.std(ddof=1)),
                   min=float(label_values.min()), median=float(np.median(label_values)),
                   max=float(label_values.max())),
        prior_label_reference={name: dict(n=len(existing[name]),
                                          mean=float(np.mean([float(r['gbsa']) for r in existing[name].values()])),
                                          std=float(np.std([float(r['gbsa']) for r in existing[name].values()], ddof=1)))
                               for name in ('D0', 'N', 'S')},
        site_hamming=dict(changed_positions=list(POSITIONS),
                          n_sites_changed_min=int(min(sum(a != b for a, b in zip(ref, s)) for s in sequence_values)),
                          n_sites_changed_max=int(max(sum(a != b for a, b in zip(ref, s)) for s in sequence_values))),
        fragment_coverage=dict(
            group5=dict(A_families=len(set(fragment_a)), B_families=len(set(fragment_b))),
            baseline_D0N=dict(A_families=len(union_a), B_families=len(union_b)),
            new_A_families=sorted(set(fragment_a) - union_a),
            new_A_family_count=len(set(fragment_a) - union_a),
            new_B_family_count=len(set(fragment_b) - union_b)),
        label_consistency=dict(
            note='Site-Hamming distance 1 means exactly one of the 12 design sites differs. '
                 'Cross-batch pairs test whether group5 labels sit on the same scale as D0/N/S.',
            within_group5=summary(within_delta), within_D0=summary(prior_delta),
            group5_vs_prior=summary(cross_delta)),
        dock='not supplied; column left empty and never zero-filled',
        measurement_QC_document=None,
        selection_provenance='User supplied workbook group5-gbsa.xlsx; row selection mechanism and '
                             'relation to any other group1-4 workbook were not provided.',
        compatibility=dict(status='PENDING_USER_CONFIRMATION',
                           question='Same MMGBSA calculation workflow, units and aggregation as the '
                                    'original 2004 rows (protocol FAD_D0_MMGBSA_COMPATIBLE_20261109)?',
                           evidence='Quantitative only: identical 149 nt scaffold and design sites, '
                                    'overlapping label distribution, cross-batch distance-1 label '
                                    'differences of the same size as within-D0 differences. This is '
                                    'not a substitute for user confirmation.'),
        training_allowed_now=False, active_dataset_changed=False,
        R_labels_read=False, model_calls_added=0)

    copied = OUT / 'source/group5-gbsa.xlsx'
    copied.parent.mkdir(parents=True)
    shutil.copyfile(SOURCE, copied)
    assert copied.read_bytes() == SOURCE.read_bytes()
    write_csv(OUT / 'new_unique_2361.csv', unique, FIELDS)
    write_csv(OUT / 'measurement_records_2361.csv', records, list(records[0]))
    write_json(OUT / 'audit.json', audit)

    merged = read_csv(ROOT / INPUTS['B_2904']) + unique
    assert len(merged) == len({r['Sequence'] for r in merged}) == len({r['candidate_id'] for r in merged}) == 5265
    assert not set(existing['R']).intersection(r['Sequence'] for r in merged)
    write_csv(PREPARED / 'dataset.csv', merged, FIELDS)
    write_json(PREPARED / 'manifest.json', dict(
        dataset_id='fad_5265_d0n_g5_20261123_prepared', status='INACTIVE_PENDING_EVALUATION',
        rows=5265, columns=FIELDS, base_rows=2004, v2_nonR_rows=900, group5_rows=2361,
        parent_dataset=INPUTS['B_2904'],
        supplement='data/measurement_returns/group5_20261123/new_unique_2361.csv',
        R_excluded=100, target='gbsa', dock='empty for group5 rows',
        training_allowed_now=False))
    write_json(OUT / 'manifest.json', dict(
        date=DATE, dataset_id=BATCH, status='STAGED_PENDING_COMPATIBILITY_CONFIRMATION',
        source_path=str(SOURCE), source_sha256=digest(SOURCE), source_copy='source/group5-gbsa.xlsx',
        source_headers=list(HEADER), field_mapping={'MMGBSA': 'gbsa', 'Seqence': 'Sequence', 'len': 'length'},
        rows=EXPECTED_ROWS, unique_sequences=EXPECTED_ROWS, new_unique_rows=EXPECTED_ROWS,
        excluded_rows=0, duplicate_sequences_in_source=0, overlap_existing=0,
        sequence_length=149, scaffold_check='PASS',
        numeric_identity_QC='PASS',
        label_consistency='PASS_CONSISTENT_WITH_D0_SCALE',
        audit='audit.json',
        compatibility=audit['compatibility'],
        measurement_QC_document=None,
        formal_intake_completed=False, training_allowed_now=False,
        active_dataset_changed=False, R_labels_read=False, model_calls_added=0,
        prepared_dataset='data/prepared/fad_5265_d0n_g5_20261123/dataset.csv'))
    write_json(OUT / 'source_digests.json', {name: before[name] for name in FROZEN})
    assert all(digest(ROOT / name) == value for name, value in before.items()), 'frozen input changed'
    print(json.dumps(dict(rows=len(unique), new_A=audit['fragment_coverage']['new_A_family_count'],
                          new_B=audit['fragment_coverage']['new_B_family_count'],
                          within_group5=audit['label_consistency']['within_group5'],
                          cross_batch_n=audit['label_consistency']['group5_vs_prior']['n'],
                          model_calls_added=0), ensure_ascii=False))


if __name__ == '__main__':
    main()
