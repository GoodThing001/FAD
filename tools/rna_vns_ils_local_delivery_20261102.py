"""Recover the saved 5090 packet and verify local delivery identity without inference."""
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TAG = 'rna_vns_ils_1000_20261102'
EVIDENCE = ROOT / 'evidence/rna_vns_ils_execution_20261102'
RECOVERED = EVIDENCE / 'recovered'
TASK = ROOT / 'reports' / TAG
POSITIONS = [115, 116, 117, 118, 119, 133, 134, 135, 136, 137, 138, 139]


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def write(path, value):
    with path.open('x', encoding='utf-8') as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n')


def code(sequence):
    return ''.join(sequence[p-1] for p in POSITIONS)


def number(value):
    result = 0
    for base in value:
        result = 4*result+'ACGU'.index(base)
    return result


def main():
    cpu, wall = time.process_time(), time.time()
    audit = read(RECOVERED / 'reports' / TAG / 'independent_audit_cached.json')
    assert audit['status'] == 'PASS_INDEPENDENT_DELIVERY_AUDIT'
    terminal = read(RECOVERED / 'runs' / (TAG+'_cpu_finalize') / 'PARKED')
    assert terminal['acceptance_ok'] and terminal['return_code'] == 3
    assert not TASK.exists()
    shutil.copytree(RECOVERED / 'reports' / TAG, TASK)
    for name in [TAG, TAG+'_cpu_finalize', 'rna_vns_audit_cache_CPU_20261102', 'rna_vns_ils_CPU_5090_20261102']:
        destination = ROOT / 'runs' / name
        assert not destination.exists()
        shutil.copytree(RECOVERED / 'runs' / name, destination)
    inventory = read(EVIDENCE / 'remote_archive_inventory.json')
    copied_files = 0
    for record in inventory['files']:
        if record['path'].startswith('reports/'+TAG+'/') or any(record['path'].startswith('runs/'+n+'/') for n in [TAG, TAG+'_cpu_finalize', 'rna_vns_audit_cache_CPU_20261102', 'rna_vns_ils_CPU_5090_20261102']):
            assert (ROOT / record['path']).stat().st_size == record['bytes']
            copied_files += 1
    packet = TASK / 'main'
    for path in packet.iterdir():
        assert path.read_bytes() == (RECOVERED / 'reports' / TAG / 'main' / path.name).read_bytes()
    active = read(ROOT / 'data/active_dataset.json')
    registered = next(r for r in rows(ROOT / 'data/registry.csv') if r['dataset_id'] == active['dataset_id'])
    assert hashlib.sha256((ROOT / active['path']).read_bytes()).hexdigest().upper() == active['sha256'].upper() == registered['sha256'].upper()
    known_rows = rows(ROOT / active['path'])
    known = {number(code(r['Sequence'])): r for r in known_rows}
    reference = read(ROOT / 'data/latest_20261021/reference.json')['reference_sequence']
    candidates = rows(packet / 'candidates_1000.csv')
    assert len(candidates) == len({r['candidate_id'] for r in candidates}) == len({r['sequence'] for r in candidates}) == 1000
    expected_R = [(r['candidate_id'], r['sequence']) for r in rows(ROOT / 'reports/one_shot_1000_design_v1_20261030/candidates_1000.csv') if r['R_external_holdout'] == 'True']
    actual_R = [(r['candidate_id'], r['sequence']) for r in candidates if r['R_external_holdout'] == 'True']
    assert actual_R == expected_R and len(actual_R) == 100
    assert [(r['candidate_id'], r['sequence']) for r in read(packet / 'R100_frozen.json')['rows']] == expected_R
    layers = Counter(r['exclusive_layer'] for r in candidates)
    assert layers == {'R': 100, 'M': 396, 'S': 82, 'C': 422}
    with np.load(TASK / 'predictions.npz') as saved:
        prediction = dict(zip(map(int, saved['keys']), map(float, saved['prediction'])))
    assert len(prediction) == 153137
    R_keys = {number(code(seq)) for _, seq in expected_R}
    assert not R_keys & prediction.keys()
    for index, r in enumerate(candidates, 1):
        s = r['sequence']
        assert len(s) == 149 and set(s) <= set('ACGU')
        assert all(s[i] == reference[i] for i in range(149) if i+1 not in POSITIONS)
        assert number(code(s)) == int(r['key']) and r['code'] == code(s) and int(r['key']) not in known
        assert int(r['selection_order']) == index
        assert r['gbsa'] == r['dock'] == r['QC'] == r['failure_reason'] == ''
        assert r['protocol_id'] == 'PENDING_PROTOCOL' and r['measurement_status'] == 'pending'
        assert (r['exclusive_layer'] == 'R') == (r['R_external_holdout'] == 'True')
        assert r['pred_gbsa'] == '' if r['exclusive_layer'] == 'R' else math.isfinite(float(r['pred_gbsa'])) and float(r['pred_gbsa']) == prediction[int(r['key'])]
    anchors = rows(packet / 'anchors.csv')
    relations = rows(packet / 'mechanism_relations.csv')
    assert len(anchors) == 8 and len(relations) == 400
    diagnostics = []
    for a in anchors:
        parent = int(a['key'])
        group = [r for r in relations if r['anchor_block'] == a['anchor_block']]
        assert Counter(r['role'] for r in group) == {'single': 36, 'directed_double': 7, 'random_double': 7}
        text = code(known[parent]['Sequence'])
        expected = {number(text[:i]+b+text[i+1:]) for i in range(12) for b in 'ACGU' if b != text[i]}
        assert {int(r['key']) for r in group if r['role'] == 'single'} == expected
        improvement = max(0., prediction[parent]-min(prediction[k] for k in expected))
        diagnostics.append({'anchor_block': int(a['anchor_block']), 'predicted_single_improvement': improvement, 'predicted_N1_stall': improvement <= 1e-6})
    M = {int(r['key']) for r in relations}-known.keys()-R_keys
    nominations = rows(packet / 'arm_nominations.csv')
    assert len(nominations) == 400 and Counter(r['arm'] for r in nominations) == {a: 80 for a in ['G', 'R0', 'D0', 'R1', 'D1']}
    arm_sets = {a: {int(r['key']) for r in nominations if r['arm'] == a} for a in ['G', 'R0', 'D0', 'R1', 'D1']}
    union = set.union(*arm_sets.values())
    S = union-known.keys()-R_keys-M
    assert {int(r['key']) for r in candidates if r['exclusive_layer'] == 'M'} == M
    assert {int(r['key']) for r in candidates if r['exclusive_layer'] == 'S'} == S
    template = rows(packet / 'labels_return_template.csv')
    assert [(r['candidate_id'], r['sequence']) for r in template] == [(r['candidate_id'], r['sequence']) for r in candidates]
    assert all(r['gbsa'] == r['QC'] == r['failure_reason'] == '' for r in template)
    ledger = read(TASK / 'call_ledger.json')
    assert ledger['model_loads_attempted'] == ledger['contexts_attempted'] == 1
    assert ledger['predicts_attempted'] == ledger['predicts_completed'] == 599
    assert ledger['views_charged'] == ledger['views_completed'] == 4792
    baseline = ROOT / 'evidence/rna_vns_ils_impl_20261102/baseline'
    unchanged = []
    for relative, stored in read(baseline / 'files.json').items():
        if relative != 'scripts/run_experiment.py':
            assert (ROOT / relative).read_bytes() == (baseline / stored).read_bytes(), relative
            unchanged.append(relative)
    assert len(unchanged) == 22
    # The dataset-format copy adds metadata only; native scientific records remain byte-identical.
    export = ROOT / 'data/latest_20261021/pending_candidates_1000_vns_ils_20261102.csv'
    fields = ['candidate_id', 'Sequence', 'gbsa', 'dock', 'length', 'batch_id', 'code', 'A', 'B', 'exclusive_layer', 'R_external_holdout', 'selection_order', 'pred_gbsa', 'protocol_id', 'measurement_status', 'QC', 'failure_reason']
    with export.open('x', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for r in candidates:
            output = {f: r.get(f, '') for f in fields}
            output.update(Sequence=r['sequence'], length=149, A=r['code'][:5], B=r['code'][5:])
            writer.writerow(output)
    exported = rows(export)
    assert [(r['candidate_id'], r['Sequence'], r['exclusive_layer'], r['R_external_holdout']) for r in exported] == [(r['candidate_id'], r['sequence'], r['exclusive_layer'], r['R_external_holdout']) for r in candidates]
    receipt = {'status': 'PASS_LOCAL_DELIVERY_IDENTITY', 'batch_id': TAG, 'authoritative_delivery_run': TAG+'_cpu_finalize',
               'copied_files_size_checked': copied_files, 'native_packet_bytes_equal': True, 'candidates': 1000, 'layers': dict(layers),
               'original_R100_ID_sequence_order_equal': True, 'protected_files_unchanged': unchanged,
               'nomination_union': len(union), 'G_D1_overlap': len(arm_sets['G'] & arm_sets['D1']), 'R1_D1_overlap': len(arm_sets['R1'] & arm_sets['D1']),
               'directed_flags': dict(Counter(r['flag'] for r in relations if r['role'] == 'directed_double')), 'anchor_diagnostics': diagnostics,
               'dataset_format_export': str(export.relative_to(ROOT)), 'model_calls_added': 0, 'measurement_submissions': 0, 'real_labels_received': 0,
               'R_truth_reads': 0, 'CPU_seconds': time.process_time()-cpu, 'wall_seconds': time.time()-wall,
               'scope': 'local recovery identity and export; full saved-record scientific audit reused from remote CPU completion'}
    write(TASK / 'local_delivery_audit.json', receipt)
    write(TASK / 'dataset_export_manifest.json', {'native_candidates': 'main/candidates_1000.csv', 'dataset_copy': str(export.relative_to(ROOT)),
          'changes': {'sequence_column': 'sequence -> Sequence', 'added_metadata': ['length', 'A', 'B'], 'native_packet_changed': False},
          'candidate_ID_sequence_layer_R_identity_unchanged': True, 'v2_preserved': True, 'selected_replacement_for_v2': False})
    print(json.dumps(receipt, ensure_ascii=False))


if __name__ == '__main__':
    main()
