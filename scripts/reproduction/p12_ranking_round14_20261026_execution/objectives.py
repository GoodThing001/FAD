"""Array definitions for lower-is-better pairwise logistic ranking."""
from __future__ import annotations

import numpy as np


def valid_pairs(training_labels):
    """Return each unequal-label unordered pair once, in local batch coordinates."""
    y = np.asarray(training_labels, dtype=np.float64)
    if y.ndim != 1 or not np.isfinite(y).all():
        raise ValueError("finite one-dimensional training labels required")
    left, right = np.triu_indices(len(y), k=1)
    unequal = y[left] != y[right]
    left, right = left[unequal], right[unequal]
    direction = np.where(y[right] > y[left], 1.0, -1.0)
    return left, right, direction


def ranknet_array(scores, training_labels):
    """Mean softplus(-t*(s_j-s_i)); temperature is fixed to one."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(training_labels, dtype=np.float64)
    if scores.shape != labels.shape or not np.isfinite(scores).all():
        raise ValueError("aligned finite scores required")
    left, right, direction = valid_pairs(labels)
    margin = direction * (scores[right] - scores[left])
    losses = np.logaddexp(0.0, -margin)
    return {"loss": float(losses.mean()) if len(losses) else 0.0,
            "valid_pairs": len(losses), "possible_pairs": len(scores)*(len(scores)-1)//2}


def ranknet_tensor(scores, training_labels):
    """Draft autograd path; labels remain float64 for exact tie decisions."""
    import torch
    from torch.nn import functional as F

    left, right, direction = valid_pairs(training_labels)
    if not len(left):
        return scores.sum() * 0.0, 0
    left = torch.as_tensor(left, dtype=torch.long, device=scores.device)
    right = torch.as_tensor(right, dtype=torch.long, device=scores.device)
    direction = torch.as_tensor(direction, dtype=scores.dtype, device=scores.device)
    return F.softplus(-direction*(scores[right]-scores[left])).mean(), len(left)
