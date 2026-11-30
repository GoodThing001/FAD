"""Frozen complete-grid selection from training-only records."""
import numpy as np
from .spec import GRID

def select_inner(records):
    """Require all four settings and all three folds; rank by mean inner Spearman."""
    cells = []
    for grid_index in range(len(GRID)):
        rows = [r for r in records if r["grid_index"] == grid_index]
        if (len(rows) != 3 or {r["fold"] for r in rows} != {0, 1, 2}
                or any(r["status"] != "COMPLETE" or not np.isfinite(r["spearman"])
                       for r in rows)):
            raise ValueError("incomplete inner procedure: no selection/promotion")
        cells.append(float(np.mean([r["spearman"] for r in rows])))
    if len(records) != 3*len(GRID):
        raise ValueError("unexpected inner record count")
    best = max(cells)
    return next(i for i, value in enumerate(cells) if best-value <= 1e-12), cells
