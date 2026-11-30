"""Anchor mechanism relations, fixed nominations and unique measurement packets."""
import math
import random
from collections import Counter
from .common import ARMS, TAG, key, decode, sequence, neighbors, require, table, write
from .search import directed


def mechanism(domain, anchors, prediction):
    records = []
    for index, parent in enumerate(anchors):
        singles = sorted(neighbors(parent))
        doubles = sorted(neighbors(parent, 2))
        ranking = directed(parent, doubles, prediction)
        require(len(ranking) >= 7, 'MECHANISM_DOUBLE_SUPPORT')
        choices = [('single', child, '', None) for child in singles]
        choices += [('directed_double', r['key'], r['flag'], r['epsilon']) for r in ranking[:7]]
        choices += [('random_double', child, 'UNIFORM_FROZEN', None) for child in domain['random_doubles'][parent]]
        for role, child, flag, epsilon in choices:
            records.append({'anchor_block': index, 'parent_key': parent, 'key': child, 'role': role,
                            'flag': flag, 'predicted_epsilon': epsilon,
                            'support': 'D0' if child in domain['known'] else 'R' if child in {r['key'] for r in domain['reserved']} else 'NEW'})
    require(len(records) == 400, 'MECHANISM_RELATIONS')
    return records


def nominate(results, known, reserved, per_block=10):
    output = []
    for arm in ARMS:
        used = set()
        blocks = sorted((r for r in results if r['arm'] == arm), key=lambda r: r['block'])
        require(len(blocks) == 8, 'MISSING_ARM_BLOCK')
        for block in blocks:
            available = [k for k in block['seen'] if k not in known and k not in reserved and k not in used]
            ranked = sorted(available, key=lambda k: (block['seen'][k], k))[:per_block]
            require(len(ranked) == per_block, 'INCOMPLETE_NOMINATIONS')
            used.update(ranked)
            output.extend({'arm': arm, 'anchor_block': block['block'], 'block_rank': i,
                           'logical_order': (i-1)*8 + block['block']+1, 'key': k,
                           'pred_gbsa': block['seen'][k]} for i, k in enumerate(ranked, 1))
    return sorted(output, key=lambda r: (ARMS.index(r['arm']), r['logical_order']))


def cover(uniform, support, count, excluded=()):
    import numpy as np
    candidates = sorted(set(uniform)-set(support)-set(excluded))
    require(len(candidates) >= count, 'COVERAGE_REFERENCE_EXHAUSTED')
    def matrix(values):
        numbers = np.asarray(values, dtype=np.uint32)
        return ((numbers[:, None] >> np.arange(22, -1, -2, dtype=np.uint32)) & 3).astype(np.uint8)
    encoded = matrix(candidates)
    fixed = matrix(sorted(set(support)))
    closest = np.full(len(candidates), 12, dtype=np.uint8)
    for i in range(0, len(candidates), 256):
        for j in range(0, len(fixed), 1024):
            d = (encoded[i:i+256, None, :] != fixed[None, j:j+1024, :]).sum(axis=2).min(axis=1)
            closest[i:i+256] = np.minimum(closest[i:i+256], d)
    active = np.ones(len(candidates), dtype=bool)
    counts = Counter(k >> 14 for k in support)
    chosen = []
    for _ in range(count):
        best_distance = int(closest[active].max())
        indices = np.flatnonzero(active & (closest == best_distance))
        selected = min(indices, key=lambda idx: (counts[candidates[int(idx)] >> 14], candidates[int(idx)]))
        value = candidates[int(selected)]
        chosen.append(value)
        active[selected] = False
        counts[value >> 14] += 1
        closest = np.minimum(closest, (encoded != encoded[selected]).sum(axis=1))
    return chosen


def assemble(domain, relations, nominations, reference, prediction, fixture=False):
    known, reserved_rows = domain['known'], domain['reserved']
    reserved = {r['key'] for r in reserved_rows}
    mechanism_keys = {r['key'] for r in relations}-set(known)-reserved
    search_keys = {r['key'] for r in nominations}-set(known)-reserved-mechanism_keys
    require(len(mechanism_keys) <= 400 and len(search_keys) <= 400, 'LAYER_BUDGET')
    count = 900-len(mechanism_keys)-len(search_keys)
    coverage = cover(domain['uniform'], set(known) | mechanism_keys | search_keys, count, reserved)
    ids = {r['key']: r['candidate_id'] for r in reserved_rows}
    prefix = 'CPU_VNS_' if fixture else 'VNS1000_'
    batch = 'CPU_FIXTURE_ONLY' if fixture else TAG
    output = []
    ordered = [(r['key'], 'R') for r in reserved_rows]
    ordered += [(k, 'M') for k in sorted(mechanism_keys)]
    ordered += [(k, 'S') for k in sorted(search_keys)]
    ordered += [(k, 'C') for k in coverage]
    for index, (value, layer) in enumerate(ordered, 1):
        output.append({'batch_id': batch, 'candidate_id': ids.get(value, prefix+f'{value:08d}'),
                       'sequence': sequence(value, reference), 'code': decode(value), 'key': value,
                       'exclusive_layer': layer, 'R_external_holdout': layer == 'R',
                       'selection_order': index, 'pred_gbsa': '' if layer == 'R' else prediction[value],
                       'gbsa': '', 'dock': '', 'protocol_id': 'PENDING_PROTOCOL',
                       'measurement_status': 'pending', 'QC': '', 'failure_reason': ''})
    require(len(output) == len({r['sequence'] for r in output}) == 1000, 'FINAL_UNIQUE_COUNT')
    require(not {r['key'] for r in output} & set(known), 'FINAL_CONTAINS_D0')
    return output


RETURN_FIELDS = ['batch_id', 'candidate_id', 'sequence', 'gbsa', 'measurement_status', 'protocol_id', 'QC',
                 'failure_reason', 'job_id', 'conformation_id', 'calculation_seed', 'result_revision',
                 'supersedes_revision', 'revision_reason', 'R_external_holdout']


def save_packet(folder, output, relations, nominations, anchors, domain, prediction, fixture=False):
    folder.mkdir(parents=True, exist_ok=False)
    by_key = {r['key']: r for r in output}
    fields = list(output[0])
    table(folder / 'candidates_1000.csv', output, fields)
    with (folder / 'candidates_1000.fasta').open('w', encoding='utf-8') as handle:
        for row in output:
            handle.write('>'+row['candidate_id']+'\n'+row['sequence']+'\n')
    order = output[:]
    random.Random(2026110601).shuffle(order)
    table(folder / 'measurement_order.csv', ({'measurement_order': i, **r} for i, r in enumerate(order, 1)), ['measurement_order']+fields)
    table(folder / 'labels_return_template.csv', output, RETURN_FIELDS)
    def relation_identity(k):
        if k in by_key:
            return by_key[k]['candidate_id']
        if k in domain['known']:
            return domain['known'][k]['candidate_id']
        return next(r['candidate_id'] for r in domain['reserved'] if r['key'] == k)
    mapped = [{**r, 'candidate_id': relation_identity(r['key'])} for r in relations]
    table(folder / 'mechanism_relations.csv', mapped, list(mapped[0]))
    mapped = [{**r, 'candidate_id': relation_identity(r['key'])} for r in nominations]
    table(folder / 'arm_nominations.csv', mapped, list(mapped[0]))
    table(folder / 'anchors.csv', ({'anchor_block': i, 'key': k, 'code': decode(k),
          'candidate_id': domain['known'][k]['candidate_id'], 'existing_gbsa': domain['known'][k]['gbsa'],
          'pred_gbsa': prediction[k]} for i, k in enumerate(anchors)),
          ['anchor_block', 'key', 'code', 'candidate_id', 'existing_gbsa', 'pred_gbsa'])
    table(folder / 'coverage.csv', (r for r in output if r['exclusive_layer'] == 'C'), fields)
    write(folder / 'R100_frozen.json', {'rows': [{k: r[k] for k in ('candidate_id', 'sequence', 'selection_order')} for r in output if r['exclusive_layer'] == 'R'], 'training_excluded': True})
    write(folder / 'manifest.json', {'batch_id': output[0]['batch_id'], 'candidate_count': 1000,
          'R_count': 100, 'nonR_count': 900, 'layers': dict(Counter(r['exclusive_layer'] for r in output)),
          'mechanism_relations': len(relations), 'logical_nominations': len(nominations),
          'fixture_only': fixture, 'measurement_submission_authorized': False,
          'protocol_id': 'PENDING_PROTOCOL', 'status': 'CPU_FIXTURE_ONLY' if fixture else 'READY_FOR_REVIEW',
          'prediction_source': 'SYNTHETIC_CPU_TABLE' if fixture else 'CANONICAL_FIXED_T_TABLE'})


def observed_neighborhood(parent_key, parent_gbsa, single_results, double_results, delta=0.0):
    def valid(record):
        if record.get('measurement_status') != 'pass' or record.get('QC') != 'pass' or record.get('sealed_R', False):
            return False
        try:
            return math.isfinite(float(record['gbsa']))
        except (KeyError, TypeError, ValueError):
            return False
    expected = set(neighbors(parent_key))
    if len(single_results) != 36 or {r.get('key') for r in single_results} != expected or not all(valid(r) for r in single_results):
        return 'UNRESOLVED_NEIGHBORHOOD'
    if min(float(r['gbsa']) for r in single_results) < parent_gbsa-delta:
        return 'NOT_SINGLE_STEP_OPTIMUM'
    require(all(r.get('key') in set(neighbors(parent_key, 2)) for r in double_results), 'WRONG_DOUBLE_IDENTITY')
    if any(valid(r) and float(r['gbsa']) < parent_gbsa-delta for r in double_results):
        return 'OBSERVED_DOUBLE_ESCAPE'
    return 'NO_OBSERVED_DOUBLE_ESCAPE'
