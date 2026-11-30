"""Prediction-free finite candidate pool and measured pre-anchor selection."""
import math
import random
from .common import key, hamming, neighbors, require, decode, table


def preanchors(frame):
    candidates = sorted(frame, key=lambda r: (float(r['gbsa']), key(r['Sequence']), r['candidate_id']))[:math.ceil(len(frame)/4)]
    chosen = [candidates.pop(0)]
    nearest = {r['candidate_id']: hamming(key(r['Sequence']), key(chosen[0]['Sequence'])) for r in candidates}
    while len(chosen) < 32:
        best = min(candidates, key=lambda r: (-nearest[r['candidate_id']], float(r['gbsa']), key(r['Sequence']), r['candidate_id']))
        candidates.remove(best)
        chosen.append(best)
        for row in candidates:
            nearest[row['candidate_id']] = min(nearest[row['candidate_id']], hamming(key(row['Sequence']), key(best['Sequence'])))
    return chosen


def build(frame, reserved, uniform_size=32768):
    known = {key(r['Sequence']): r for r in frame}
    forbidden = {r['key'] for r in reserved}
    require(not set(known) & forbidden, 'R_IN_D0')
    parents = preanchors(frame)
    sources = {}
    def add(value, source):
        if value not in forbidden:
            sources.setdefault(value, []).append(source)
    for value, row in known.items():
        add(value, 'D0:' + row['candidate_id'])
        for child in neighbors(value):
            add(child, 'single:' + row['candidate_id'])
    for row in parents:
        for child in neighbors(key(row['Sequence']), 2):
            add(child, 'double:' + row['candidate_id'])
    aa = {value >> 14 for value in known}
    bb = {value & ((1 << 14)-1) for value in known}
    for a in sorted(aa):
        for b in sorted(bb):
            add((a << 14) | b, 'seen_AB')
    rng = random.Random(20261102)
    uniform = set()
    while len(uniform) < uniform_size:
        value = rng.randrange(4**12)
        if value not in known and value not in forbidden:
            uniform.add(value)
    for value in sorted(uniform):
        add(value, 'uniform_Q')
    random_doubles = {}
    for index, row in enumerate(parents, 1):
        value = key(row['Sequence'])
        random_doubles[value] = random.Random(2026110700 + index).sample(sorted(neighbors(value, 2)), 7)
    return {'known': known, 'reserved': reserved, 'preanchors': parents, 'sources': sources,
            'X': frozenset(sources), 'P': frozenset(set(sources)-set(known)),
            'uniform': uniform, 'random_doubles': random_doubles}


def save(domain, folder):
    table(folder / 'candidate_pool.csv', ({'code': decode(k), 'key': k, 'known_D0': k in domain['known'],
          'sources': domain['sources'][k]} for k in sorted(domain['X'])), ['code', 'key', 'known_D0', 'sources'])
    table(folder / 'random_doubles_frozen.csv', ({'parent_key': k, 'rank': rank, 'key': child,
          'code': decode(child)} for k, children in domain['random_doubles'].items() for rank, child in enumerate(children, 1)),
          ['parent_key', 'rank', 'key', 'code'])


def choose_anchors(domain, prediction):
    def order(row):
        k = key(row['Sequence'])
        single = list(neighbors(k))
        require(all(c in prediction for c in single), 'PREANCHOR_SINGLE_SUPPORT_MISSING')
        return (max(0.0, prediction[k]-min(prediction[c] for c in single)), prediction[k], k)
    candidates = sorted(domain['preanchors'], key=order)[:16]
    selected = [candidates.pop(0)]
    while len(selected) < 8:
        best = min(candidates, key=lambda r: (-min(hamming(key(r['Sequence']), key(a['Sequence'])) for a in selected), order(r)))
        candidates.remove(best)
        selected.append(best)
    return [key(r['Sequence']) for r in selected]
