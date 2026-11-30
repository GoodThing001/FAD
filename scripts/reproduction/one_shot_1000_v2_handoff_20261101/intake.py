"""Auditable partial returns and corrections, split by the frozen R100 list."""
from __future__ import annotations

import math
from pathlib import Path

from .storage import Context, FIELDS, ReturnError, TAG, load_current, now, read, table, write


def validate_record(ctx: Context, raw: dict, row_number: int, previous: dict | None) -> dict:
    def reject(code):
        raise ReturnError(code, row_number)
    if None in raw or any(not isinstance(raw.get(key), str) for key in FIELDS):
        reject('RETURN_ROW_FIELDS_MISSING')
    candidate_id = raw['candidate_id']
    if candidate_id not in ctx.by_id:
        reject('UNKNOWN_CANDIDATE_ID')
    if raw['batch_id'] != TAG:
        reject('BATCH_ID_MISMATCH')
    if raw['sequence'] != ctx.by_id[candidate_id]['sequence']:
        reject('FULL_SEQUENCE_MISMATCH')
    if raw['protocol_id'] != ctx.protocol:
        reject('PROTOCOL_ID_MISMATCH')
    status = raw['measurement_status']
    if status not in ('pending', 'pass', 'fail'):
        reject('INVALID_MEASUREMENT_STATUS')
    gbsa = raw['gbsa'].strip()
    reason = raw['failure_reason'].strip()
    qc = raw['QC'].strip().lower()
    if status == 'pass':
        try:
            finite = math.isfinite(float(gbsa))
        except (ValueError, TypeError):
            finite = False
        if not finite:
            reject('PASS_REQUIRES_FINITE_TRUE_GBSA')
        if qc != 'pass' or reason:
            reject('PASS_QC_OR_FAILURE_REASON_INVALID')
    elif status == 'fail':
        if gbsa:
            reject('FAIL_GBSA_MUST_BE_EMPTY')
        if not reason or qc != 'fail':
            reject('FAIL_REQUIRES_REASON_AND_QC_FAIL')
    elif gbsa or reason or qc not in ('', 'pending'):
        reject('PENDING_CANNOT_CONTAIN_OUTCOME')
    try:
        revision = int(raw['result_revision'])
        supersedes = int(raw['supersedes_revision']) if raw['supersedes_revision'] else None
    except (TypeError, ValueError):
        reject('INVALID_RESULT_REVISION')
    if revision < 1:
        reject('INVALID_RESULT_REVISION')
    if status != 'pending':
        if previous is None:
            if revision != 1 or supersedes is not None or raw['revision_reason'].strip():
                reject('INITIAL_RESULT_REQUIRES_REVISION_1')
        else:
            if revision == 1:
                reject('ALREADY_RETURNED_USE_EXPLICIT_REVISION')
            if (revision != previous['result_revision'] + 1
                    or supersedes != previous['result_revision']
                    or not raw['revision_reason'].strip()):
                reject('CORRECTION_REQUIRES_NEXT_REVISION_AND_REASON')
    result = {key: raw[key] for key in FIELDS}
    result.update(gbsa=gbsa, failure_reason=reason, QC=qc,
                  result_revision=revision, supersedes_revision=supersedes,
                  R_external_holdout=str(candidate_id in ctx.R))
    return result


def synchronize_parked(ctx: Context, state: dict) -> None:
    targets = ((ctx.cp / 'state.json', False), (ctx.cp / 'PARKED', False),
               (ctx.run / 'PARKED', True))
    for path, nested in targets:
        value = read(path)
        body = value['parked_detail'] if nested else value
        body['pending'] = state['pending_total']
        body['label_returns_v2'] = {'received_total': state['received_total'],
                                   'pending_total': state['pending_total'],
                                   'state_file': 'label_returns_v2/state.json'}
        write(path, value)


def receive(root: Path, input_file: Path) -> dict:
    ctx = Context(root, require_protocol=True)
    if (ctx.store / 'R_revealed.json').exists():
        raise ReturnError('RETURN_SERIES_ALREADY_REVEALED')
    fields, incoming = table(input_file)
    if len(fields) != len(set(fields)) or not set(FIELDS) <= set(fields):
        raise ReturnError('RETURN_TEMPLATE_FIELDS_MISSING_OR_DUPLICATE')
    ids = [row.get('candidate_id') for row in incoming]
    if len(ids) != len(set(ids)):
        raise ReturnError('DUPLICATE_CANDIDATE_ID')
    non_r = load_current(ctx.store / 'nonR/current.json')
    sealed = load_current(ctx.store / 'sealed_R/current.json')
    accepted_non_r, accepted_r = [], []
    for index, raw in enumerate(incoming, 2):
        old = (sealed if raw['candidate_id'] in ctx.R else non_r).get(raw['candidate_id'])
        record = validate_record(ctx, raw, index, old)
        if record['measurement_status'] == 'pending':
            continue
        if record['candidate_id'] in ctx.R:
            accepted_r.append(record)
        else:
            accepted_non_r.append(record)
    if not accepted_non_r and not accepted_r:
        return {'status': 'NO_NEW_RESULTS', 'received_rows': 0, 'model_calls_added': 0}
    state = ctx.public_state()
    sequence = state['receipt_sequence'] + 1
    receipt_id = f'receipt_{sequence:06d}'
    received_at = now()
    # All rows are validated before any label or receipt is written.
    ctx.initialize()
    for group, records, current in (('nonR', accepted_non_r, non_r),
                                     ('sealed_R', accepted_r, sealed)):
        if not records:
            continue
        with (ctx.store / group / 'events.jsonl').open('a', encoding='utf-8') as stream:
            import json
            for record in records:
                event = {'receipt_id': receipt_id, 'received_at': received_at, 'record': record}
                stream.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + '\n')
                current[record['candidate_id']] = record
        write(ctx.store / group / 'current.json', current)
    state.update(protocol_id=ctx.protocol, receipt_sequence=sequence,
                 received_total=len(non_r) + len(sealed), pending_total=1000 - len(non_r) - len(sealed),
                 nonR_received=len(non_r), R_sealed_received=len(sealed))
    receipt = {'status': 'RECEIVED', 'receipt_id': receipt_id, 'received_at': received_at,
               'received_rows': len(accepted_non_r) + len(accepted_r),
               'nonR_rows_received': len(accepted_non_r), 'R_rows_sealed': len(accepted_r),
               'received_total': state['received_total'], 'pending_total': state['pending_total'],
               'model_calls_added': 0, 'measurement_submissions': 0}
    write(ctx.store / 'receipts' / f'{receipt_id}.json', receipt)
    write(ctx.store / 'state.json', state)
    synchronize_parked(ctx, state)
    return receipt


def non_r_records(ctx: Context) -> list[dict]:
    current = load_current(ctx.store / 'nonR/current.json')
    # The export path never opens the R store.
    if any(key in ctx.R for key in current):
        raise ReturnError('R_FOUND_IN_NONR_STORE')
    records = []
    for candidate_id in sorted(current):
        row = current[candidate_id]
        if row['measurement_status'] == 'pass':
            record = dict(row)
            record['supersedes_revision'] = '' if row['supersedes_revision'] is None else row['supersedes_revision']
            records.append(record)
    return records


def export_non_r(root: Path, output: Path) -> dict:
    from .storage import csv_text, write_csv
    ctx = Context(root, require_protocol=True)
    records = non_r_records(ctx)
    expected = b'\xef\xbb\xbf' + csv_text(records).encode('utf-8')
    if output.exists():
        if output.read_bytes() != expected:
            raise ReturnError('EXPORT_EXISTS_CHOOSE_NEW_OUTPUT')
    else:
        write_csv(output, records)
    return {'status': 'EXPORTED_NONR_VALID_LABELS', 'rows': len(records),
            'R_rows': 0, 'model_calls_added': 0}
