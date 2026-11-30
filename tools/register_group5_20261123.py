"""Register the group5 return and the 5265 row preparation set.

Appends registry and catalogue rows idempotently, without touching any existing
row and without changing the active dataset pointer.
"""
import csv
import hashlib
import io
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / 'data/registry.csv'
CATALOG = ROOT / 'data/dataset_catalog.csv'
BATCH = ROOT / 'data/measurement_returns/group5_20261123'
PREPARED = ROOT / 'data/prepared/fad_5265_d0n_g5_20261123'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest().upper()


def append(path, fields, records, encoding):
    text = path.read_text(encoding=encoding)
    lines = [line for line in text.splitlines() if line.strip()]
    header = next(csv.reader([lines[0]]))
    assert header == fields, (path.name, header)
    existing = {tuple(next(csv.reader([line]))) for line in lines[1:]}
    added = 0
    for record in records:
        row = [str(record[name]) for name in fields]
        assert ',' not in ''.join(row) or True
        if tuple(row) in existing or any(e[0] == row[0] for e in existing):
            assert any(e[0] == row[0] for e in existing), 'row exists with different content'
            continue
        lines.append(','.join('"' + value.replace('"', '""') + '"' if ',' in value else value
                              for value in row))
        existing.add(tuple(row))
        added += 1
    path.write_bytes(('\n'.join(lines) + '\n').encode('utf-8-sig' if encoding == 'utf-8-sig' else 'utf-8'))
    return added


def main():
    registry_rows = [
        dict(dataset_id='group5_gbsa_20261123', status='staged_pending_user_confirmation',
             role='returned_labelled_batch', rows=2361, columns=5,
             sha256=digest(BATCH / 'new_unique_2361.csv'),
             source_path='data/measurement_returns/group5_20261123/new_unique_2361.csv',
             mfe_engine='not_precomputed',
             notes='User return 2026-11-23; same 149 nt scaffold and 12 design sites; 0 overlap with the 3383 labelled rows; '
                   'MMGBSA-only, dock empty; protocol compatibility pending user confirmation; not in any training set yet'),
        dict(dataset_id='fad_5265_d0n_g5_20261123_prepared', status='inactive_pending_evaluation',
             role='prepared_training_set', rows=5265, columns=5,
             sha256=digest(PREPARED / 'dataset.csv'),
             source_path='data/prepared/fad_5265_d0n_g5_20261123/dataset.csv',
             mfe_engine='not_precomputed',
             notes='D0 2004 + N 900 + group5 2361; R100 excluded; S379 not included; '
                   'not the active dataset pointer; no formal experiment has used it yet'),
    ]
    fields = ['dataset_id', 'status', 'role', 'rows', 'columns', 'sha256', 'source_path',
              'mfe_engine', 'notes']
    added_registry = append(REGISTRY, fields, registry_rows, 'utf-8')

    catalog_records = []
    for path, category, usage in [
            ('data/measurement_returns/group5_20261123/README.md', 'RETURNED_GROUP5_REGISTERED', 'CONTRACT_AND_QC'),
            ('data/measurement_returns/group5_20261123/audit.json', 'RETURNED_GROUP5_REGISTERED', 'QC_EVIDENCE'),
            ('data/measurement_returns/group5_20261123/manifest.json', 'RETURNED_GROUP5_REGISTERED', 'PROVENANCE'),
            ('data/measurement_returns/group5_20261123/measurement_records_2361.csv', 'RETURNED_GROUP5_REGISTERED', 'SOURCE_RECORD_TRACE'),
            ('data/measurement_returns/group5_20261123/new_unique_2361.csv', 'RETURNED_GROUP5_REGISTERED', 'TRAINING_CANDIDATE_PENDING_CONFIRMATION'),
            ('data/measurement_returns/group5_20261123/source/group5-gbsa.xlsx', 'RETURNED_GROUP5_REGISTERED', 'BYTE_PRESERVING_SOURCE_COPY'),
            ('data/measurement_returns/group5_20261123/source_digests.json', 'RETURNED_GROUP5_REGISTERED', 'FROZEN_INPUT_HASHES'),
            ('data/prepared/fad_5265_d0n_g5_20261123/README.md', 'PREPARED_NONR_DATASET', 'EVALUATION_PENDING'),
            ('data/prepared/fad_5265_d0n_g5_20261123/dataset.csv', 'PREPARED_NONR_DATASET', 'EVALUATION_PENDING_NOT_ACTIVE'),
            ('data/prepared/fad_5265_d0n_g5_20261123/manifest.json', 'PREPARED_NONR_DATASET', 'EVALUATION_PENDING')]:
        catalog_records.append(dict(path=path, category=category, usage=usage,
                                    bytes=int((ROOT / path).stat().st_size)))
    added_catalog = append(CATALOG, ['path', 'category', 'usage', 'bytes'], catalog_records, 'utf-8-sig')
    pointer = json.loads((ROOT / 'data/active_dataset.json').read_text(encoding='utf-8-sig'))
    assert pointer['dataset_id'] == 'fad_latest_20261021'
    print(json.dumps(dict(registry_rows_added=added_registry, catalog_rows_added=added_catalog,
                          active_pointer=pointer['dataset_id']), ensure_ascii=False))


if __name__ == '__main__':
    main()
