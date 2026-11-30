"""Identical saved-record audit with memoized pure sequence geometry."""
from functools import lru_cache
from pathlib import Path
import sys
from . import independent_audit as reference


def audit(task, root, fixture=False):
    for name, capacity in [('word', 262144), ('number', 524288), ('dist', 524288), ('doubles_of', 8192)]:
        original = getattr(reference, name)
        if not hasattr(original, 'cache_info'):
            setattr(reference, name, lru_cache(maxsize=capacity)(original))
    original_cell = reference.cell
    @lru_cache(maxsize=262144)
    def fixed_cell(value, anchors):
        return original_cell(value, anchors)
    reference.cell = lambda value, anchors: fixed_cell(value, tuple(anchors))
    receipt = reference.audit_packet(Path(task), Path(root), fixture)
    if any(name == 'torch' or name.startswith('torch.') or name == 'tabicl' for name in sys.modules):
        raise RuntimeError('MODEL_MODULE_IMPORTED_BY_CPU_AUDIT')
    receipt['geometry_cache'] = 'pure word/number/distance/neighborhood/cell; validation rules unchanged'
    receipt['model_calls_added'] = 0
    return receipt
