"""Original five-arm policies restricted to a labelable finite pool."""
from collections import Counter
from dataclasses import dataclass
import random
import numpy as np
from scripts.reproduction.rna_vns_ils_20261102.common import neighbors, hamming
from scripts.reproduction.rna_vns_ils_20261102.search import Geometry, directed, search
from scripts.reproduction.rna_vns_ils_20261102.selection import cover
from .common import derived

ARMS = ['G', 'R0', 'D0', 'R1', 'D1']


@dataclass(frozen=True)
class Visible:
    known: dict
    candidate_keys: tuple


def visible(frame, keys, spec):
    # Only initial labels cross the selection boundary.
    known = {int(keys[i]): {'gbsa': float(frame[i]['gbsa']), 'candidate_id': frame[i]['candidate_id']} for i in spec['L']}
    return Visible(known, tuple(sorted(int(keys[i]) for i in spec['U'])))


def preanchors(view):
    eligible = sorted(view.known, key=lambda k: (view.known[k]['gbsa'], k, view.known[k]['candidate_id']))[:(len(view.known)+3)//4]
    selected = [eligible.pop(0)]
    while len(selected) < 32:
        chosen = min(eligible, key=lambda k: (-min(hamming(k, a) for a in selected), view.known[k]['gbsa'], k, view.known[k]['candidate_id']))
        selected.append(chosen)
        eligible.remove(chosen)
    return selected


def queries(view):
    parents = preanchors(view)
    values = set(view.known) | set(view.candidate_keys)
    for parent in parents:
        values.update(neighbors(parent))
        values.update(neighbors(parent, 2))
    return sorted(values)


def anchors(view, prediction):
    def rank(parent):
        return max(0., prediction[parent]-min(prediction[k] for k in neighbors(parent))), prediction[parent], parent
    eligible = sorted(preanchors(view), key=rank)[:16]
    selected = [eligible.pop(0)]
    while len(selected) < 8:
        chosen = min(eligible, key=lambda k: (-min(hamming(k, a) for a in selected), rank(k)))
        selected.append(chosen)
        eligible.remove(chosen)
    return selected


def choose(view, prediction, seed, save_search=None, cap=4096, transitions=4096):
    known, U = set(view.known), set(view.candidate_keys)
    assert not known & U
    assert known | U <= prediction.keys()
    chosen_anchors = anchors(view, prediction)
    parents = preanchors(view)
    relations, results, nominations = [], [], []
    # Original mechanism quotas; unavailable oracle sequences are never assigned labels.
    for block, parent in enumerate(chosen_anchors):
        ranked = directed(parent, sorted(neighbors(parent, 2)), prediction)[:7]
        random_double = random.Random(2026110700+parents.index(parent)+1).sample(sorted(neighbors(parent, 2)), 7)
        entries = [('single', k, '') for k in sorted(neighbors(parent))]
        entries += [('directed_double', r['key'], r['flag']) for r in ranked]
        entries += [('random_double', k, 'UNIFORM_FROZEN') for k in random_double]
        for role, key, flag in entries:
            relations.append({'block': block, 'parent': parent, 'key': key, 'role': role, 'flag': flag,
                              'availability': 'L' if key in known else 'U' if key in U else 'UNLABELABLE'})
    M = {r['key'] for r in relations if r['key'] in U}
    geometry = Geometry(known | U)
    for arm in ARMS:
        already = set()
        for block in range(8):
            result = search(arm, seed, block, chosen_anchors, geometry, U, prediction, cap, transitions)
            trace = result['trace']
            eligible = sorted((k for k in result['seen'] if k in U and k not in already), key=lambda k: (result['seen'][k], k))[:10]
            already.update(eligible)
            nominations.extend({'arm': arm, 'block': block, 'rank': rank, 'key': k} for rank, k in enumerate(eligible, 1))
            results.append({'arm': arm, 'block': block, 'queries': len(trace), 'nominations': len(eligible),
                            'full_N1_stalls': sum(e['stall_type'] == 'PREDICTED_N1_STALL' for e in result['events']),
                            'pool_boundary_events': sum(e['stall_type'] == 'POOL_BOUNDARY' for e in result['events'])})
            if save_search:
                save_search(arm, block, result)
    S = {r['key'] for r in nominations}-M
    C = cover(U, known | M | S, 900-len(M)-len(S))
    VNS = sorted(M) + sorted(S) + C
    baseline = np.random.default_rng(derived(seed, 10+400)).choice(sorted(U), 900, replace=False).tolist()
    greedy = sorted(U, key=lambda k: (prediction[k], k))[:900]
    choices = {'v2_R': baseline, 'VNS': VNS, 'greedy': greedy}
    assert all(len(v) == len(set(v)) == 900 and set(v) <= U for v in choices.values())
    return choices, {'anchors': chosen_anchors, 'relations': relations, 'nominations': nominations, 'runs': results,
                     'M': sorted(M), 'S': sorted(S), 'C': C, 'raw_nomination_slots': len(nominations),
                     'unfilled_nomination_slots': 400-len(nominations), 'mechanism_available': dict(Counter(r['availability'] for r in relations)),
                     'complete_measured_N1_anchors': sum(all(k in known | U for k in neighbors(a)) for a in chosen_anchors)}
