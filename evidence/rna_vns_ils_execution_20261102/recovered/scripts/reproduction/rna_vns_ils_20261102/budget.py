"""Persistent attempt accounting and fixed task deadlines."""
import math
import time
from .common import read, write, require

LIMITS = {'model_loads_attempted': 1, 'contexts_attempted': 1, 'predicts_attempted': 599, 'views_charged': 4792}


class Ledger:
    def __init__(self, path, started, clock=time.time):
        self.path, self.started, self.clock = path, started, clock
        self.values = read(path) if path.exists() else {k: 0 for k in (
            'model_loads_attempted', 'model_loads_completed', 'contexts_attempted', 'contexts_completed',
            'predicts_attempted', 'predicts_completed', 'views_charged', 'views_completed')}
        self.model_started = None
        write(self.path, self.values)
    def tick(self):
        now = self.clock()
        require(now-self.started <= 24*3600, 'TASK_CALENDAR_LIMIT')
        if self.model_started is not None:
            require(now-self.model_started <= 6*3600, 'MODEL_WALL_LIMIT')
    def charge(self, **increments):
        self.tick()
        updated = dict(self.values)
        for key, amount in increments.items():
            updated[key] += amount
            require(updated[key] <= LIMITS.get(key, math.inf), 'BUDGET_'+key)
        self.values = updated
        write(self.path, self.values)


def gpu_limit(total_gib, free_gib):
    limit = math.floor(min(0.8*total_gib, free_gib-2)*4)/4
    require(limit >= 2, 'INSUFFICIENT_GPU_HEADROOM')
    return limit
