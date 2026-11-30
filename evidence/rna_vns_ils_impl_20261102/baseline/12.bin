"""Versioned protocol packets without altering frozen generation artifacts."""
import hashlib
import json
from pathlib import Path
import shutil

from .records import TAG, TASK, PENDING, FINAL_CSV, FIELDS, ReturnError, now, read, table, write, write_csv

ENTRYPOINT = f'scripts/reproduction/{TAG}/entrypoint.py'
PACKET_FILES = ('candidates_1000.csv', 'candidates_1000.fasta', 'measurement_order.csv',
                'labels_return_template.csv', 'family_annotations.csv', 'R100_frozen.json', 'manifest.json')
FROZEN_FILES = tuple(f'reports/{TAG}/main/{name}' for name in PACKET_FILES) + (
    f'reports/{TAG}/generation/selection.json', f'reports/{TAG}/call_ledger.json',
    f'configs/experiments/{TAG}/scorer.json', f'configs/experiments/{TAG}/candidates.json',
    f'runs/{TAG}/config.json', f'runs/{TAG}/run_manifest.json', f'runs/{TAG}/metrics.csv', FINAL_CSV)
POSITIONS = (115, 116, 117, 118, 119, 133, 134, 135, 136, 137, 138, 139)
SPEC_FIELDS = ('protocol_id', 'approval_status', 'approved_by', 'target', 'direction', 'units',
               'old_label_compatibility', 'computation_method', 'system_definition',
               'conformation_handling', 'qc_rules', 'failure_rules', 'recalculation_rules')


def is_batch(config):
    return config.get('name') == TAG and config.get('entrypoint') == ENTRYPOINT


def validate_dataset(root):
    active = read(root / 'data/active_dataset.json')
    registered = [r for r in table(root / 'data/registry.csv')[1] if r['dataset_id'] == active['dataset_id']]
    original = read(root / f'runs/{TAG}/run_manifest.json')['canonical_data']
    # The registered experiment contract requires the existing dataset digest.
    actual = hashlib.sha256((root / active['path']).read_bytes()).hexdigest().upper()
    if (active['dataset_id'] != 'fad_latest_20261021' or len(registered) != 1
            or actual != active['sha256'].upper() or actual != registered[0]['sha256'].upper()
            or actual != original['sha256'].upper()):
        raise ReturnError('ACTIVE_DATASET_CHANGED')
    return {'dataset_id': active['dataset_id'], 'data_sha256': actual}


def validate_candidates(root):
    out = root / 'reports' / TAG
    source = out / 'main/candidates_1000.csv'
    if source.read_bytes() != (root / FINAL_CSV).read_bytes():
        raise ReturnError('FINAL_DATASET_CSV_DIFFERS_FROM_MAIN')
    records = table(source)[1]
    selection = read(out / 'generation/selection.json')
    frozen = read(out / 'main/R100_frozen.json')
    original_r = read(root / 'reports/one_shot_1000_design_v1_20261030/R100_frozen.json')['draw_order']
    original = {r['candidate_id']: r['sequence'] for r in table(root / 'reports/one_shot_1000_design_v1_20261030/candidates_1000.csv')[1]
                if r['R_external_holdout'] == 'True'}
    if (len(records) != 1000 or len(original_r) != 100 or len(selection['main_nonR']) != 900
            or len({r['candidate_id'] for r in records}) != 1000
            or len({r['Sequence'] for r in records}) != 1000
            or [r['code'] for r in records] != original_r + selection['main_nonR']
            or frozen['draw_order'] != original_r or selection['R100'] != original_r
            or read(out / 'main/manifest.json')['purpose'] != 'PRIMARY_REVIEW_BATCH'):
        raise ReturnError('FROZEN_MAIN_OR_R100_CHANGED')
    if frozen['rows'] != [{'candidate_id': r['candidate_id'], 'sequence': r['Sequence']} for r in records[:100]]:
        raise ReturnError('FROZEN_R_ROWS_CHANGED')
    reference = read(root / 'data/latest_20261021/reference.json')['reference_sequence']
    for index, row in enumerate(records):
        seq = row['Sequence']
        if (len(seq) != 149 or set(seq) - set('ACGU')
                or ''.join(seq[p-1] for p in POSITIONS) != row['code']
                or any(seq[i] != reference[i] for i in range(149) if i+1 not in POSITIONS)
                or row['batch_id'] != TAG or row['gbsa'] or row['dock']
                or row['protocol_id'] != PENDING or row['measurement_status'] != 'pending'
                or row['R_external_holdout'] != str(index < 100)
                or row['exclusive_layer'] != ('R' if index < 100 else 'TRAIN')):
            raise ReturnError('FROZEN_CANDIDATE_IDENTITY_INVALID')
        if index < 100 and original.get(row['candidate_id']) != seq:
            raise ReturnError('ORIGINAL_R_ID_OR_SEQUENCE_CHANGED')
    return [dict(r, sequence=r['Sequence']) for r in records]


def saved_record(cp, relative):
    return cp / 'protocol_frozen_records_v2' / f'{FROZEN_FILES.index(relative):02d}_{Path(relative).name}'


def require_frozen(root, cp):
    for relative in FROZEN_FILES:
        if (root / relative).read_bytes() != saved_record(cp, relative).read_bytes():
            raise ReturnError('FROZEN_GENERATION_ARTIFACT_CHANGED')


def require_parked(root, protocol):
    run = root / 'runs' / TAG
    state = read(run / 'checkpoints/state.json')
    marker = read(run / 'PARKED')
    if (not (run / 'checkpoints/PARKED').is_file() or (run / 'DONE').exists()
            or (run / 'FAILED').exists() or not marker.get('acceptance_ok')
            or marker.get('return_code') != 3 or state.get('status') != 'awaiting_labels'):
        raise ReturnError('PARKED_BATCH_REQUIRED')
    for value in (state, read(run / 'checkpoints/PARKED'), marker['parked_detail']):
        if value['protocol_id'] != protocol:
            raise ReturnError('PARKED_PROTOCOL_MISMATCH')


def validate_current_packet(cp, binding):
    folder = cp / binding['handoff_directory']
    if read(folder / 'binding.json') != binding:
        raise ReturnError('CURRENT_BINDING_REVISION_CHANGED')
    for name in PACKET_FILES:
        source = saved_record(cp, f'reports/{TAG}/main/{name}')
        if name.endswith('.csv') and 'protocol_id' in table(source)[0]:
            fields, expected = table(source)
            for row in expected:
                row['protocol_id'] = binding['protocol_id']
            if table(folder / name) != (fields, expected):
                raise ReturnError('HANDOFF_CSV_CHANGED')
        elif name == 'manifest.json':
            expected = dict(read(source), protocol_id=binding['protocol_id'],
                            protocol_binding='VERSIONED_V2_HANDOFF', binding_revision=binding['revision'])
            if read(folder / name) != expected:
                raise ReturnError('HANDOFF_MANIFEST_CHANGED')
        elif source.read_bytes() != (folder / name).read_bytes():
            raise ReturnError('HANDOFF_IDENTITY_FILE_CHANGED')
    if read(folder / 'protocol_specification.json') != binding['protocol_specification']:
        raise ReturnError('PROTOCOL_SPECIFICATION_CHANGED')


def returned_results_exist(cp):
    store = cp / 'label_returns_v2'
    if (store / 'state.json').exists() and read(store / 'state.json')['received_total']:
        return True
    return any(p.exists() and p.stat().st_size for p in
               (store / 'nonR/events.jsonl', store / 'sealed_R/events.jsonl'))


def validate_spec(protocol, specification):
    if (protocol == PENDING or set(specification) != set(SPEC_FIELDS)
            or any(not isinstance(specification[k], str) or not specification[k].strip() for k in SPEC_FIELDS)
            or specification['protocol_id'] != protocol or specification['approval_status'] != 'APPROVED'
            or specification['target'] != 'gbsa' or specification['direction'] != 'minimize'):
        raise ReturnError('APPROVED_COMPLETE_PROTOCOL_SPECIFICATION_REQUIRED')


def bind_protocol(root, protocol=None, specification=None):
    run = root / 'runs' / TAG
    cp = run / 'checkpoints'
    if not is_batch(read(run / 'config.json')):
        raise ReturnError('WRONG_BATCH_ENTRYPOINT')
    identity = validate_dataset(root)
    candidates = validate_candidates(root)
    pointer = cp / 'protocol_binding.json'
    current = read(pointer) if pointer.exists() else None
    previous = current['protocol_id'] if current else PENDING
    requested = previous if protocol is None else protocol.strip()
    if not requested:
        raise ReturnError('PROTOCOL_ID_REQUIRED')
    require_parked(root, previous)
    if current:
        require_frozen(root, cp)
        validate_current_packet(cp, current)
    if current and requested == previous:
        if specification is not None and specification != current['protocol_specification']:
            raise ReturnError('PROTOCOL_ID_REUSED_WITH_DIFFERENT_SPECIFICATION')
        return dict(current, changed=False, initialized=False)
    if previous != PENDING and requested == PENDING:
        raise ReturnError('KNOWN_PROTOCOL_CANNOT_RETURN_TO_PENDING')
    if returned_results_exist(cp):
        raise ReturnError('PROTOCOL_LOCKED_AFTER_ANY_RESULT')
    if requested != PENDING:
        validate_spec(requested, specification or {})
    elif specification is not None:
        raise ReturnError('PENDING_PROTOCOL_CANNOT_HAVE_APPROVED_SPEC')
    if not current:
        baseline = cp / 'protocol_frozen_records_v2'
        baseline.mkdir(exist_ok=False)
        for relative in FROZEN_FILES:
            shutil.copy2(root / relative, saved_record(cp, relative))
        initial = cp / 'protocol_initial_state_v2'
        initial.mkdir(exist_ok=False)
        for source, name in ((run / 'PARKED', 'run_PARKED'), (cp / 'PARKED', 'checkpoint_PARKED'), (cp / 'state.json', 'state.json')):
            shutil.copy2(source, initial / name)
    revision = current['revision'] + 1 if current else 0
    relative = f'protocol_handoffs_v2/revision_{revision:04d}'
    folder = cp / relative
    folder.mkdir(parents=True, exist_ok=False)
    binding = dict(identity, batch_id=TAG, run_id=TAG, revision=revision, protocol_id=requested,
                   approved_protocols=[] if requested == PENDING else [requested],
                   protocol_specification=specification, handoff_directory=relative, binding_at=now(),
                   status='PENDING_PROTOCOL' if requested == PENDING else 'BOUND_AWAITING_MEASUREMENT',
                   run_marker='PARKED', model_calls_added=0, measurement_submissions=0,
                   selected_candidate_csv=FINAL_CSV, candidate_count=1000, R_count=100)
    for name in PACKET_FILES:
        source = saved_record(cp, f'reports/{TAG}/main/{name}')
        if name.endswith('.csv') and 'protocol_id' in table(source)[0]:
            fields, records = table(source)
            for row in records:
                row['protocol_id'] = requested
            write_csv(folder / name, records, fields)
        elif name == 'manifest.json':
            write(folder / name, dict(read(source), protocol_id=requested,
                  protocol_binding='VERSIONED_V2_HANDOFF', binding_revision=revision))
        else:
            shutil.copy2(source, folder / name)
    write(folder / 'protocol_specification.json', specification)
    write(folder / 'binding.json', binding)
    for path in (cp / 'state.json', cp / 'PARKED', run / 'PARKED'):
        value = read(path)
        body = value['parked_detail'] if path == run / 'PARKED' else value
        body['protocol_id'] = requested
        body['pending'] = body.get('pending', 1000)
        body['generation_new_real_labels'] = body.pop('new_real_labels', body.get('generation_new_real_labels', 0))
        body['protocol_binding_state'] = 'checkpoints/protocol_binding.json'
        write(path, value)
    returns_state = cp / 'label_returns_v2/state.json'
    if returns_state.exists():
        write(returns_state, dict(read(returns_state), protocol_id=requested))
    with (cp / 'protocol_changes_v2.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(json.dumps({'at': binding['binding_at'], 'from_protocol': previous,
              'to_protocol': requested, 'revision': revision, 'handoff_directory': relative,
              'model_calls_added': 0}, ensure_ascii=False) + '\n')
    write(pointer, binding)
    require_frozen(root, cp)
    validate_current_packet(cp, binding)
    return dict(binding, changed=requested != previous, initialized=current is None)


def resume_metadata(root, run_id, protocol, ingest):
    if ingest is not None or protocol is not None:
        raise ReturnError('USE_V2_DEDICATED_BIND_PROTOCOL_OR_RECEIVE_CLI')
    result = bind_protocol(root)
    print(json.dumps({'status': 'PARKED', 'batch_id': TAG,
          'protocol_id': result['protocol_id'], 'handoff_directory': result['handoff_directory'],
          'model_calls_added': 0, 'measurement_submissions': 0}, ensure_ascii=False))
    return 3
