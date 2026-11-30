"""Frozen batch context and label-return storage, without model imports."""
from __future__ import annotations

import csv
import io
import json
from datetime import datetime, timezone
from pathlib import Path

from scripts.reproduction.one_shot_1000_design_v1_20261030 import protocol_binding as binding

TAG = binding.TAG
TASK = 'one_shot_1000_label_return_v1_20261031'
FIELDS = ('batch_id', 'candidate_id', 'sequence', 'gbsa', 'measurement_status',
          'protocol_id', 'QC', 'failure_reason', 'job_id', 'conformation_id',
          'calculation_seed', 'result_revision', 'supersedes_revision',
          'revision_reason', 'R_external_holdout')


class ReturnError(ValueError):
    def __init__(self, code: str, row: int | None = None):
        self.code = code
        self.row = row
        super().__init__(code)


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read(path: Path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                               allow_nan=False) + '\n', encoding='utf-8')


def csv_text(records, fields=FIELDS) -> str:
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=list(fields))
    writer.writeheader()
    writer.writerows(records)
    return stream.getvalue()


def write_csv(path: Path, records, fields=FIELDS) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b'\xef\xbb\xbf' + csv_text(records, fields).encode('utf-8'))


def table(path: Path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        fields = list(reader.fieldnames or [])
        return fields, list(reader)


def load_current(path: Path) -> dict:
    return read(path) if path.exists() else {}


class Context:
    def __init__(self, root: Path, require_protocol: bool = False):
        self.root = root
        self.run = root / 'runs' / TAG
        self.cp = self.run / 'checkpoints'
        self.out = root / 'reports' / TAG
        self.store = self.cp / 'label_returns_v1'
        self.binding = read(self.cp / 'protocol_binding.json')
        self.protocol = self.binding['protocol_id']
        if require_protocol and (self.protocol == binding.PENDING
                or self.binding['approved_protocols'] != [self.protocol]):
            raise ReturnError('REAL_APPROVED_PROTOCOL_REQUIRED')
        config = read(self.run / 'config.json')
        if not binding.is_one_shot(config):
            raise ReturnError('WRONG_BATCH_ENTRYPOINT')
        binding.validate_dataset(root, config)
        binding.require_frozen(root, self.cp)
        binding.validate_current_packet(self.cp, self.binding)
        self.candidates = binding.validate_candidates(root)
        self.by_id = {row['candidate_id']: row for row in self.candidates}
        frozen_r = set(read(self.out / 'R100_frozen.json')['draw_order'])
        self.R = {row['candidate_id'] for row in self.candidates if row['code'] in frozen_r}
        if len(self.R) != 100:
            raise ReturnError('FROZEN_R_IDENTITY_INVALID')
        state = read(self.cp / 'state.json')
        if (not (self.cp / 'PARKED').exists() or not (self.run / 'PARKED').exists()
                or (self.run / 'DONE').exists() or state['status'] != 'awaiting_labels'
                or state['protocol_id'] != self.protocol):
            raise ReturnError('PARKED_BATCH_REQUIRED')

    def public_state(self) -> dict:
        path = self.store / 'state.json'
        if path.exists():
            state = read(path)
            if state['received_total'] and state['protocol_id'] != self.protocol:
                raise ReturnError('RETURN_PROTOCOL_CHANGED')
            return dict(state, protocol_id=self.protocol)
        return {'batch_id': TAG, 'protocol_id': self.protocol, 'received_total': 0,
                'pending_total': 1000, 'nonR_received': 0, 'R_sealed_received': 0,
                'receipt_sequence': 0, 'model_calls_added': 0, 'measurement_submissions': 0}

    def initialize(self) -> None:
        for group in ('nonR', 'sealed_R', 'receipts'):
            (self.store / group).mkdir(parents=True, exist_ok=True)
        for group in ('nonR', 'sealed_R'):
            path = self.store / group / 'current.json'
            if not path.exists():
                write(path, {})
        write(self.store / 'state.json', self.public_state())


def prepare(root: Path) -> dict:
    ctx = Context(root)
    revision = ctx.binding['revision']
    destination = root / 'reports' / TASK / f'revision_{revision:04d}'
    records = []
    for candidate in ctx.candidates:
        row = {key: '' for key in FIELDS}
        row.update(batch_id=TAG, candidate_id=candidate['candidate_id'],
                   sequence=candidate['sequence'], measurement_status='pending',
                   protocol_id=ctx.protocol, result_revision='1',
                   R_external_holdout=str(candidate['candidate_id'] in ctx.R))
        records.append(row)
    template = destination / 'labels_return_template_v1.csv'
    metadata = {'schema_version': 'label_return_v1', 'batch_id': TAG,
                'binding_revision': revision, 'protocol_id': ctx.protocol,
                'approved_protocols': ctx.binding['approved_protocols'],
                'handoff_directory': ctx.binding['handoff_directory'],
                'template_path': template.relative_to(root).as_posix(),
                'candidate_count': 1000, 'R_count': 100,
                'added_fields': ['failure_reason', 'result_revision',
                                 'supersedes_revision', 'revision_reason'],
                'identity_rule': 'frozen candidate_id and full sequence; R from frozen list',
                'original_template_preserved': True, 'model_calls_added': 0,
                'measurement_submissions': 0}
    if template.exists():
        fields, saved = table(template)
        if fields != list(FIELDS) or saved != records or read(destination / 'manifest.json') != metadata:
            raise ReturnError('PREPARATION_RECORD_CHANGED')
    else:
        destination.mkdir(parents=True, exist_ok=False)
        write_csv(template, records)
        write(destination / 'manifest.json', metadata)
    ctx.initialize()
    write(ctx.cp / 'measurement_preparation_v1.json', metadata)
    return {'status': 'PREPARED', 'protocol_id': ctx.protocol, 'candidate_count': 1000,
            'return_template': str(template), 'binding_handoff_directory': ctx.binding['handoff_directory'],
            'model_calls_added': 0, 'measurement_submissions': 0}
