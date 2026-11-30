"""Freeze-record checks and an explicit, one-time R100 release command."""
from __future__ import annotations

import math
from datetime import datetime, timezone
from pathlib import Path
import shutil

from .intake import non_r_records
from .storage import Context, FIELDS, ReturnError, TAG, load_current, now, read, table, write, write_csv


def string_rows(records):
    return [{key: '' if row[key] is None else str(row[key]) for key in FIELDS} for row in records]


def prediction_rows(ctx: Context, path: Path, old: bool) -> list[dict]:
    fields, records = table(path)
    if len(fields) != 3 or set(fields) != {'candidate_id', 'sequence', 'pred_gbsa'}:
        raise ReturnError('R_PREDICTION_FIELDS_INVALID')
    expected_ids = sorted(ctx.R, key=lambda key: ctx.by_id[key]['code'])
    if [r['candidate_id'] for r in records] != expected_ids:
        raise ReturnError('R_PREDICTIONS_MUST_MATCH_FROZEN_QUERY_ORDER')
    for row in records:
        key = row['candidate_id']
        if row['sequence'] != ctx.by_id[key]['sequence']:
            raise ReturnError('R_PREDICTION_SEQUENCE_MISMATCH')
        try:
            value = float(row['pred_gbsa'])
        except (ValueError, TypeError):
            raise ReturnError('R_PREDICTIONS_NOT_FINITE') from None
        if not math.isfinite(value):
            raise ReturnError('R_PREDICTIONS_NOT_FINITE')
    return records


def query_contract(ctx):
    return {'query_set': 'R100_only', 'ordering': 'ACGU_12_code', 'max_batch_rows': 256,
            'candidate_ids': sorted(ctx.R, key=lambda key: ctx.by_id[key]['code'])}


def model_record(ctx: Context, path: Path, role: str, expected_training: list[str], expected_nonr: list) -> dict:
    record = read(path)
    if set(record) != {'status', 'role', 'model_id', 'dataset_id', 'target',
                       'frozen_at', 'scorer_identity', 'training_candidate_ids',
                       'base_data_sha256', 'seed', 'query_contract', 'nonR_training_rows'}:
        raise ReturnError('MODEL_FREEZE_FIELDS_INVALID')
    scorer = read(ctx.root / f'configs/experiments/{TAG}/scorer.json')
    if (record.get('status') != 'FROZEN' or record.get('role') != role
            or record.get('dataset_id') != 'fad_latest_20261021'
            or record.get('target') != 'gbsa'
            or record.get('scorer_identity') != scorer
            or record.get('training_candidate_ids') != expected_training
            or record.get('base_data_sha256', '').upper() != ctx.identity['data_sha256']
            or record.get('seed') != 20261030
            or record.get('query_contract') != query_contract(ctx)
            or record.get('nonR_training_rows') != expected_nonr
            or not record.get('model_id')):
        raise ReturnError('MODEL_FREEZE_RECORD_INVALID')
    try:
        frozen_at = datetime.fromisoformat(record['frozen_at'].replace('Z', '+00:00'))
        if frozen_at.tzinfo is None or frozen_at > datetime.now(timezone.utc):
            raise ValueError()
    except (KeyError, ValueError, TypeError):
        raise ReturnError('MODEL_FREEZE_TIMESTAMP_INVALID') from None
    return record


def freeze_evaluation(root: Path, request_file: Path) -> dict:
    ctx = Context(root, require_protocol=True)
    if (ctx.store / 'R_revealed.json').exists():
        raise ReturnError('CANNOT_CHANGE_MODELS_AFTER_R_REVEAL')
    request = read(request_file)
    if request.get('batch_id') != TAG or not request.get('freeze_reason', '').strip():
        raise ReturnError('EVALUATION_FREEZE_REQUEST_INVALID')
    def source(value):
        return (request_file.parent / value).resolve()
    non_r_export = source(request['nonR_export'])
    fields, snapshot = table(non_r_export)
    expected_snapshot = string_rows(non_r_records(ctx))
    if fields != list(FIELDS) or snapshot != expected_snapshot:
        raise ReturnError('NONR_TRAINING_EXPORT_IS_NOT_CURRENT')
    _, original = table(root / 'data/latest_20261021/dataset.csv')
    old_training = sorted(r['candidate_id'] for r in original)
    new_training = sorted(old_training + [r['candidate_id'] for r in snapshot])
    old_path = source(request['old_model']['model_record'])
    new_path = source(request['new_model']['model_record'])
    old_predictions = source(request['old_model']['R_predictions'])
    new_predictions = source(request['new_model']['R_predictions'])
    old = model_record(ctx, old_path, 'old_T_D0', old_training, [])
    new = model_record(ctx, new_path, 'new_T_D0_plus_valid_nonR', new_training, snapshot)
    if old['model_id'] == new['model_id']:
        raise ReturnError('OLD_AND_NEW_MODEL_IDS_MUST_DIFFER')
    old_r = prediction_rows(ctx, old_predictions, True)
    new_r = prediction_rows(ctx, new_predictions, False)
    freezes = ctx.store / 'evaluation_freezes'
    number = len(list(freezes.glob('freeze_*'))) + 1 if freezes.exists() else 1
    freeze_id = f'freeze_{number:06d}'
    destination = freezes / freeze_id
    destination.mkdir(parents=True, exist_ok=False)
    for source_path, name in ((old_path, 'old_model.json'), (new_path, 'new_model.json'),
                              (old_predictions, 'old_R_predictions.csv'),
                              (new_predictions, 'new_R_predictions.csv'),
                              (non_r_export, 'nonR_training_export.csv')):
        shutil.copy2(source_path, destination / name)
    record = {'freeze_id': freeze_id, 'batch_id': TAG, 'protocol_id': ctx.protocol,
              'registered_at': now(), 'freeze_reason': request['freeze_reason'],
              'old_model_record': old, 'new_model_record': new,
              'old_R_prediction_rows': old_r, 'new_R_prediction_rows': new_r,
              'nonR_training_rows': snapshot, 'model_calls_added': 0,
              'R_labels_read': False}
    write(destination / 'freeze_record.json', record)
    write(ctx.store / 'evaluation_freeze.json', {'freeze_id': freeze_id,
          'record_path': f'evaluation_freezes/{freeze_id}/freeze_record.json',
          'protocol_id': ctx.protocol, 'registered_at': record['registered_at']})
    return {'status': 'FROZEN_EVALUATION_RECORDS_REGISTERED', 'freeze_id': freeze_id,
            'R_prediction_rows_per_model': 100, 'nonR_training_rows': len(snapshot),
            'R_labels_read': False, 'model_calls_added': 0}


def reveal_r(root: Path, freeze_id: str, output: Path) -> dict:
    ctx = Context(root, require_protocol=True)
    pointer_path = ctx.store / 'evaluation_freeze.json'
    if not pointer_path.exists():
        raise ReturnError('BOTH_MODEL_AND_R_PREDICTION_FREEZES_REQUIRED')
    pointer = read(pointer_path)
    if pointer['freeze_id'] != freeze_id:
        raise ReturnError('ACTIVE_EVALUATION_FREEZE_ID_REQUIRED')
    directory = ctx.store / 'evaluation_freezes' / freeze_id
    gate = read(directory / 'freeze_record.json')
    if gate['protocol_id'] != ctx.protocol:
        raise ReturnError('EVALUATION_FREEZE_PROTOCOL_MISMATCH')
    if (read(directory / 'old_model.json') != gate['old_model_record']
            or read(directory / 'new_model.json') != gate['new_model_record']
            or prediction_rows(ctx, directory / 'old_R_predictions.csv', True) != gate['old_R_prediction_rows']
            or prediction_rows(ctx, directory / 'new_R_predictions.csv', False) != gate['new_R_prediction_rows']):
        raise ReturnError('FROZEN_EVALUATION_RECORD_CHANGED')
    if string_rows(non_r_records(ctx)) != gate['nonR_training_rows']:
        raise ReturnError('NONR_TRAINING_CHANGED_AFTER_MODEL_FREEZE')
    released = ctx.store / 'R_revealed.json'
    if released.exists():
        previous = read(released)
        if previous['freeze_id'] != freeze_id or previous['output'] != str(output.resolve()):
            raise ReturnError('R_REVEAL_ALREADY_FIXED')
        return {'status': 'ALREADY_REVEALED', 'freeze_id': freeze_id, 'rows': 100, 'model_calls_added': 0}
    if ctx.public_state()['received_total'] != 1000:
        raise ReturnError('ALL_RETURNS_MUST_BE_PASS_OR_FAIL_BEFORE_ONE_TIME_REVEAL')
    sealed = load_current(ctx.store / 'sealed_R/current.json')
    if set(sealed) != ctx.R:
        raise ReturnError('SEALED_R100_NOT_COMPLETE')
    if output.exists():
        raise ReturnError('REVEAL_OUTPUT_EXISTS')
    records = []
    for candidate_id in sorted(ctx.R, key=lambda key: ctx.by_id[key]['code']):
        record = dict(sealed[candidate_id])
        record['supersedes_revision'] = '' if record['supersedes_revision'] is None else record['supersedes_revision']
        records.append(record)
    write_csv(output, records)
    receipt = {'status': 'R100_REVEALED_FOR_FIXED_EVALUATION', 'freeze_id': freeze_id,
               'output': str(output.resolve()), 'rows': 100, 'revealed_at': now(),
               'model_calls_added': 0, 'model_training_performed': False}
    write(released, receipt)
    return receipt
