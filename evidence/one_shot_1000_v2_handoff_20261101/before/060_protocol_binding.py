"""Metadata-only protocol binding for the parked one-shot batch."""
from __future__ import annotations

import csv
import hashlib
import json
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

TAG = 'one_shot_1000_design_v1_20261030'
ENTRYPOINT = f'scripts/reproduction/{TAG}/entrypoint.py'
PENDING = 'PENDING_PROTOCOL'
PACKET_FILES = ('candidates_1000.csv', 'candidates_1000.fasta',
                'measurement_order.csv', 'labels_return_template.csv',
                'anchors.csv', 'mechanism_neighborhoods.csv',
                'coverage_families.csv', 'R100_frozen.json')
FROZEN_FILES = tuple(f'reports/{TAG}/{name}' for name in PACKET_FILES) + (
    f'reports/{TAG}/selection.json',
    f'reports/{TAG}/coverage_selection_trace.csv',
    f'reports/{TAG}/selection_order.csv',
    f'reports/{TAG}/call_ledger.json',
    f'reports/{TAG}/候选1000条_审阅交付包.zip',
    f'reports/{TAG}/evaluation_protocol.md',
    f'runs/{TAG}/config.json',
    f'runs/{TAG}/run_manifest.json',
    f'runs/{TAG}/metrics.csv',
    f'configs/experiments/{TAG}/execution.json',
    f'configs/experiments/{TAG}/scorer.json',
)


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding='utf-8-sig'))


def csv_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        return list(reader.fieldnames or []), list(reader)


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                               allow_nan=False) + '\n', encoding='utf-8')


def is_one_shot(config: dict) -> bool:
    return config.get('name') == TAG and config.get('entrypoint') == ENTRYPOINT


def validate_dataset(root: Path, config: dict) -> dict:
    active = read(root / 'data/active_dataset.json')
    _, registry = csv_rows(root / 'data/registry.csv')
    entries = [r for r in registry if r['dataset_id'] == active['dataset_id']]
    if (config.get('dataset_id') != 'fad_latest_20261021'
            or active['dataset_id'] != config['dataset_id'] or len(entries) != 1):
        raise ValueError('Protocol binding requires the original active dataset')
    expected = entries[0]['sha256'].upper()
    # Registered dataset identity is required by the existing resume contract.
    actual = hashlib.sha256((root / active['path']).read_bytes()).hexdigest().upper()
    original = read(root / f'runs/{TAG}/run_manifest.json')['canonical_data']
    if (actual != expected or expected != active['sha256'].upper()
            or expected != original['sha256'].upper()
            or entries[0]['status'].startswith('retired')):
        raise ValueError('Registered dataset identity changed')
    return {'dataset_id': active['dataset_id'], 'data_sha256': actual}


def require_parked(run: Path, protocol: str) -> None:
    for path in (run / 'PARKED', run / 'checkpoints/PARKED'):
        if not path.is_file():
            raise ValueError('Protocol binding requires both PARKED markers')
    if (run / 'DONE').exists() or (run / 'FAILED').exists():
        raise ValueError('Protocol binding requires a parked awaiting-labels run')
    state = read(run / 'checkpoints/state.json')
    checkpoint = read(run / 'checkpoints/PARKED')
    marker = read(run / 'PARKED')
    if (state.get('status') != 'awaiting_labels' or state.get('pending') != 1000
            or marker.get('return_code') != 3 or not marker.get('acceptance_ok')):
        raise ValueError('Run is not awaiting all 1000 labels')
    for value in (state, checkpoint, marker.get('parked_detail', {})):
        if (value.get('protocol_id') != protocol
                or value.get('measurement_submissions') != 0
                or value.get('new_labels') != 0):
            raise ValueError('Parked protocol or measurement state differs from binding')


def require_no_returned_labels(root: Path, checkpoint: Path) -> None:
    returns_state = checkpoint / 'label_returns_v1/state.json'
    if returns_state.exists() and read(returns_state).get('received_total', 0):
        raise ValueError('Labels already received by the isolated label-return interface')
    inspect = [root / f'reports/{TAG}/candidates_1000.csv',
               root / f'reports/{TAG}/labels_return_template.csv']
    if (checkpoint / 'ledger.csv').is_file():
        inspect.append(checkpoint / 'ledger.csv')
    inspect.extend(checkpoint.glob('protocol_handoffs/revision_*/labels_return_template.csv'))
    for path in inspect:
        _, records = csv_rows(path)
        if any(r.get('gbsa', '').strip() or r.get('measured_gbsa', '').strip()
               or r.get('measurement_status', '').lower() in ('pass', 'fail')
               for r in records):
            raise ValueError(f'Labels or QC outcomes already returned: {path.name}')
    returned = list(checkpoint.glob('pending_batches/batches/batch_*/labels.csv'))
    returned += list(checkpoint.glob('pending_batches/batches/batch_*/failures.csv'))
    returned += list(checkpoint.glob('protocol_handoffs/revision_*/labels.csv'))
    returned += list(checkpoint.glob('protocol_handoffs/revision_*/failures.csv'))
    for path in returned:
        if csv_rows(path)[1]:
            raise ValueError(f'Returned measurement file is nonempty: {path.name}')


def validate_candidates(root: Path) -> list[dict[str, str]]:
    out = root / 'reports' / TAG
    _, records = csv_rows(out / 'candidates_1000.csv')
    selection = read(out / 'selection.json')
    frozen_r = read(out / 'R100_frozen.json')['draw_order']
    if (len(records) != 1000 or len({r['candidate_id'] for r in records}) != 1000
            or len({r['sequence'] for r in records}) != 1000
            or [r['code'] for r in records] != selection['selection_order']
            or selection['R'] != frozen_r or len(frozen_r) != 100):
        raise ValueError('Frozen candidate or R100 identity differs')
    for row in records:
        k = row['code']
        if (row['exclusive_layer'] != selection['owner'][k]
                or (row['R_external_holdout'] == 'True') != (k in frozen_r)
                or row['protocol_id'] != PENDING or row['gbsa'].strip()):
            raise ValueError('Candidate ownership, external-test flag or source protocol changed')
    return records


def require_frozen(root: Path, checkpoint: Path) -> None:
    for relative in FROZEN_FILES:
        if (root / relative).read_bytes() != saved_record(checkpoint, relative).read_bytes():
            raise ValueError(f'Frozen artifact changed: {relative}')


def saved_record(checkpoint: Path, relative: str) -> Path:
    index = FROZEN_FILES.index(relative)
    return checkpoint / 'protocol_frozen_records' / f'{index:02d}_{Path(relative).name}'


def update_csv_protocol(source: Path, target: Path, protocol: str) -> None:
    fields, records = csv_rows(source)
    for row in records:
        row['protocol_id'] = protocol
    with target.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def validate_current_packet(checkpoint: Path, binding: dict) -> None:
    revision = checkpoint / binding['handoff_directory']
    fingerprint = read(checkpoint / 'fingerprint.json')
    manifest = read(checkpoint / 'batch_manifest.json')
    if (fingerprint != read(revision / 'fingerprint.json')
            or manifest != read(revision / 'batch_manifest.json')
            or manifest['fingerprint'] != fingerprint
            or fingerprint['config']['protocol_id'] != binding['protocol_id']
            or manifest['protocol_id'] != binding['protocol_id']
            or (checkpoint / 'ledger.csv').read_bytes()
            != (revision / 'candidates_1000.csv').read_bytes()):
        raise ValueError('Current protocol metadata differs from its saved revision')
    for name in PACKET_FILES:
        source = saved_record(checkpoint, f'reports/{TAG}/{name}')
        target = revision / name
        if name.endswith('.csv'):
            fields, original = csv_rows(source)
            actual_fields, actual = csv_rows(target)
            if 'protocol_id' in fields:
                for row in original:
                    row['protocol_id'] = binding['protocol_id']
                if fields != actual_fields or original != actual:
                    raise ValueError(f'Current handoff candidate metadata changed: {name}')
                continue
        if source.read_bytes() != target.read_bytes():
            raise ValueError(f'Current handoff frozen record changed: {name}')


def bind_protocol(root: Path, run_id: str, protocol: str | None,
                  ingest: str | None = None) -> dict:
    if ingest is not None:
        raise ValueError('This entry binds protocol metadata only; label ingestion needs separate authorization')
    if run_id != TAG:
        raise ValueError('Protocol entry is scoped to the frozen one-shot batch')
    run = root / 'runs' / run_id
    checkpoint = run / 'checkpoints'
    config = read(run / 'config.json')
    if not is_one_shot(config):
        raise ValueError('Run does not use the frozen one-shot entrypoint')
    current_path = checkpoint / 'protocol_binding.json'
    current = read(current_path) if current_path.exists() else None
    old_protocol = current['protocol_id'] if current else PENDING
    requested = old_protocol if protocol is None else protocol.strip()
    if not requested:
        raise ValueError('Protocol ID must be nonblank')
    if current and old_protocol != PENDING and requested == PENDING:
        raise ValueError('A known protocol cannot be reset to PENDING_PROTOCOL')
    require_parked(run, old_protocol)
    identity = validate_dataset(root, config)
    require_no_returned_labels(root, checkpoint)
    records = validate_candidates(root)
    if current:
        require_frozen(root, checkpoint)
        validate_current_packet(checkpoint, current)
        if requested == old_protocol:
            return dict(current, changed=False, initialized=False)
    else:
        baseline = checkpoint / 'protocol_frozen_records'
        if baseline.exists():
            raise ValueError('Protocol baseline already exists without a current binding; inspect saved records')
        baseline.mkdir()
        for relative in FROZEN_FILES:
            shutil.copy2(root / relative, saved_record(checkpoint, relative))
        initial = checkpoint / 'protocol_initial_state'
        initial.mkdir()
        for source, name in ((run / 'PARKED', 'run_PARKED'),
                             (checkpoint / 'PARKED', 'checkpoint_PARKED'),
                             (checkpoint / 'state.json', 'state.json')):
            shutil.copy2(source, initial / name)
    revision_number = current['revision'] + 1 if current else 0
    relative_directory = f'protocol_handoffs/revision_{revision_number:04d}'
    revision = checkpoint / relative_directory
    revision.mkdir(parents=True, exist_ok=False)
    for name in PACKET_FILES:
        source = saved_record(checkpoint, f'reports/{TAG}/{name}')
        if name.endswith('.csv') and 'protocol_id' in csv_rows(source)[0]:
            update_csv_protocol(source, revision / name, requested)
        else:
            shutil.copy2(source, revision / name)
    at = datetime.now(timezone.utc).isoformat()
    approved = [] if requested == PENDING else [requested]
    fingerprint = dict(identity, run_id=run_id, batch_id=TAG,
        config={'protocol_id': requested, 'approved_protocols': approved},
        identity_comparison='exact saved cells and file bytes; no candidate reselection',
        candidate_identity=[{k: row[k] for k in ('candidate_id', 'sequence', 'code',
                            'exclusive_layer', 'R_external_holdout', 'selection_order')}
                            for row in records],
        R100_codes=read(saved_record(checkpoint, f'reports/{TAG}/R100_frozen.json'))['draw_order'],
        frozen_record_paths=list(FROZEN_FILES), frozen_record_directory='protocol_frozen_records')
    manifest = dict(identity, run_id=run_id, batch_id=TAG, revision=revision_number,
        protocol_id=requested, approved_protocols=approved, pending=1000,
        external_holdout=100, quota=dict(Counter(r['exclusive_layer'] for r in records)),
        candidate_package_status='READY_FOR_REVIEW', state='awaiting_labels',
        measurement_submissions=0, model_calls_added=0, binding_at=at,
        fingerprint=fingerprint)
    binding = dict(identity, run_id=run_id, batch_id=TAG, revision=revision_number,
        protocol_id=requested, approved_protocols=approved,
        status='awaiting_protocol' if requested == PENDING else 'bound_awaiting_measurement',
        run_state='awaiting_labels', run_marker='PARKED',
        handoff_directory=relative_directory, binding_at=at,
        model_calls_added=0, measurement_submissions=0)
    write_json(revision / 'fingerprint.json', fingerprint)
    write_json(revision / 'batch_manifest.json', manifest)
    write_json(revision / 'binding.json', binding)
    shutil.copy2(revision / 'candidates_1000.csv', checkpoint / 'ledger.csv')
    write_json(checkpoint / 'fingerprint.json', fingerprint)
    write_json(checkpoint / 'batch_manifest.json', manifest)
    for path in (checkpoint / 'state.json', checkpoint / 'PARKED', run / 'PARKED'):
        value = read(path)
        body = value['parked_detail'] if path == run / 'PARKED' else value
        if body['protocol_id'] != requested:
            body['protocol_id'] = requested
            write_json(path, value)
    event = dict(at=at, action='bind_protocol' if current else 'initialize_protocol_binding',
                 from_protocol_id=old_protocol, to_protocol_id=requested,
                 from_revision=current['revision'] if current else None,
                 to_revision=revision_number, handoff_directory=relative_directory,
                 model_calls_added=0, measurement_submissions=0)
    with (checkpoint / 'protocol_changes.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(event, ensure_ascii=False) + '\n')
    write_json(current_path, binding)
    require_frozen(root, checkpoint)
    require_parked(run, requested)
    validate_current_packet(checkpoint, binding)
    return dict(binding, changed=requested != old_protocol, initialized=current is None)


def resume_metadata(root: Path, run_id: str, protocol: str | None,
                    ingest: str | None) -> int:
    result = bind_protocol(root, run_id, protocol, ingest)
    print('[protocol-metadata] ' + json.dumps(result, ensure_ascii=False))
    print('[PARKED] awaiting_labels; model_calls_added=0; measurement_submissions=0')
    return 3
