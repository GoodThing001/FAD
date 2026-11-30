"""Five paired policies with charged queries and regional restart archives."""
from functools import lru_cache
import math
import random
from .common import ARMS, hamming, neighbors, single_support, require


class Geometry:
    def __init__(self, universe):
        self.universe = frozenset(universe)
    @lru_cache(maxsize=16384)
    def adjacent(self, parent, radius):
        return tuple(sorted(c for c in neighbors(parent, radius) if c in self.universe))


class QueryOracle:
    def __init__(self, prediction, allowed, cap):
        self.__prediction = prediction
        self.allowed = allowed
        self.cap = cap
        self.seen = {}
        self.trace = []
    def request(self, candidates, reason, parent=None, transition=0, chain=0, observe=None):
        require(set(candidates) <= self.allowed, 'QUERY_OUTSIDE_X')
        for candidate in sorted(set(candidates)):
            if candidate in self.seen:
                continue
            if len(self.seen) >= self.cap:
                break
            value = float(self.__prediction[candidate])
            require(math.isfinite(value), 'NONFINITE_PREDICTION')
            self.seen[candidate] = value
            self.trace.append((candidate, value, parent, reason, transition, chain))
            if observe is not None:
                observe(candidate, value)
        return [c for c in candidates if c in self.seen]
    def score(self, candidate):
        require(candidate in self.seen, 'UNQUERIED_SCORE_ACCESS')
        return self.seen[candidate]


class RegionalArchive:
    def __init__(self, anchors, per_cell=4):
        self.anchors = anchors
        self.per_cell = per_cell
        self.cells = {}
        self.uses = {}
    def cell(self, value):
        d, region = min((hamming(value, anchor), i) for i, anchor in enumerate(self.anchors))
        layer = 0 if d <= 1 else 1 if d == 2 else 2 if d <= 4 else 3
        return region * 4 + layer
    def observe(self, value, score):
        cell = self.cell(value)
        members = self.cells.setdefault(cell, {})
        members[value] = score
        self.cells[cell] = dict(sorted(members.items(), key=lambda item: (item[1], item[0]))[:self.per_cell])
    def restart(self):
        if not self.cells:
            return None
        cell = min(self.cells, key=lambda c: (self.uses.get(c, 0), c))
        self.uses[cell] = self.uses.get(cell, 0) + 1
        value = min(self.cells[cell], key=lambda k: (self.cells[cell][k], k))
        return value, cell


def directed(parent, candidates, seen, tolerance=1e-6):
    qualified, fallback = [], []
    for child in candidates:
        if child not in seen:
            continue
        first, second = single_support(parent, child)
        support = first in seen and second in seen
        epsilon = seen[child]-seen[first]-seen[second]+seen[parent] if support else None
        record = {'key': child, 'support': [first, second], 'epsilon': epsilon,
                  'flag': 'QUALIFIED' if support and seen[first] >= seen[parent]-tolerance and seen[second] >= seen[parent]-tolerance and seen[child] < seen[parent]-tolerance and epsilon < 0 else 'FALLBACK_NO_PREDICTED_BARRIER' if support else 'INCOMPLETE_SINGLE_SUPPORT'}
        if record['flag'] == 'QUALIFIED':
            qualified.append(record)
        fallback.append(record)
    qualified.sort(key=lambda r: (seen[r['key']], r['epsilon'], r['key']))
    used = {r['key'] for r in qualified}
    fallback = sorted((r for r in fallback if r['key'] not in used), key=lambda r: (seen[r['key']], r['key']))
    return qualified + fallback


def search(arm, seed, block, anchors, geometry, candidates, prediction, cap=4096, transition_cap=4096):
    require(arm in ARMS, 'UNKNOWN_ARM')
    candidates = tuple(sorted(candidates))
    require(len(candidates) >= 7, 'INITIAL_POOL_TOO_SMALL')
    starts = [anchors[block]] + random.Random(seed * 16 + block).sample(candidates, 7)
    restart_rng = random.Random(seed * 64 + block * 2)
    double_rng = random.Random(seed * 64 + block * 2 + 1)
    oracle = QueryOracle(prediction, geometry.universe, cap)
    archive = RegionalArchive(anchors) if arm.endswith('1') else None
    observer = archive.observe if archive else None
    oracle.request(starts, 'initial', observe=observer)
    chains = starts[:]
    idle = [0] * 8
    events = []
    for transition in range(1, transition_cap + 1):
        if len(oracle.seen) >= cap:
            break
        chain = (transition-1) % 8
        parent = chains[chain]
        if parent not in oracle.seen:
            break
        before = len(oracle.seen)
        singles = geometry.adjacent(parent, 1)
        visited_singles = oracle.request(singles, 'single', parent, transition, chain, observer)
        improvement = [c for c in visited_singles if oracle.score(c) < oracle.score(parent)-1e-6]
        event = {'transition': transition, 'chain': chain, 'parent': parent, 'queries_before': before,
                 'single_count_in_X': len(singles), 'single_queries_complete': len(visited_singles) == len(singles),
                 'stall_type': None, 'selected': None, 'action': None}
        if improvement:
            selected = min(improvement, key=lambda c: (oracle.score(c), c))
            event.update(selected=selected, action='single_improvement')
        else:
            complete = len(singles) == 36 and len(visited_singles) == 36
            event['stall_type'] = 'PREDICTED_N1_STALL' if complete else 'POOL_BOUNDARY'
            selected = None
            if arm != 'G' and len(oracle.seen) < cap:
                doubles = geometry.adjacent(parent, 2)
                landing = double_rng.choice(doubles) if doubles else None
                event['random_landing_frozen'] = landing
                visited_doubles = oracle.request(doubles, 'double', parent, transition, chain, observer)
                event['double_count_in_X'] = len(doubles)
                event['double_queries_complete'] = len(visited_doubles) == len(doubles)
                if arm.startswith('D'):
                    ranked = directed(parent, visited_doubles, oracle.seen)
                    if ranked:
                        selected = ranked[0]['key']
                        event['directed_record'] = ranked[0]
                elif landing in oracle.seen:
                    selected = landing
                elif landing is not None:
                    event['action'] = 'budget_truncated_random_landing'
                if selected is not None:
                    event['action'] = 'double_perturbation'
            if selected is None and len(oracle.seen) < cap:
                archived = archive.restart() if archive else None
                selected = archived[0] if archived else restart_rng.choice(candidates)
                event['restart_cell'] = archived[1] if archived else None
                oracle.request([selected], 'restart', parent, transition, chain, observer)
                event['action'] = 'archive_restart' if archived else 'uniform_restart'
            event['selected'] = selected
        after = len(oracle.seen)
        restarted = event['action'] in ('archive_restart', 'uniform_restart')
        idle[chain] = idle[chain]+1 if after == before and not restarted else 0
        if idle[chain] >= 3 and after < cap:
            archived = archive.restart() if archive else None
            selected = archived[0] if archived else restart_rng.choice(candidates)
            oracle.request([selected], 'idle_restart', parent, transition, chain, observer)
            event.update(selected=selected, action='archive_idle_restart' if archived else 'uniform_idle_restart', restart_cell=archived[1] if archived else None)
            idle[chain] = 0
        selected = event['selected']
        if selected in oracle.seen:
            chains[chain] = selected
        event['queries_after'] = len(oracle.seen)
        events.append(event)
    return {'arm': arm, 'seed': seed, 'block': block, 'initial_points': starts, 'cap': cap,
            'trace': oracle.trace, 'events': events, 'seen': oracle.seen,
            'archive': {str(c): list(members) for c, members in archive.cells.items()} if archive else {},
            'stop_reason': 'QUERY_CAP' if len(oracle.seen) >= cap else 'TRANSITION_CAP'}
