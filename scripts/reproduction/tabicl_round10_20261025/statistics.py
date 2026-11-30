"""Predeclared paired intervals and cost ratios."""
import numpy as np


def paired(candidate,baseline,level=.975):
    delta=np.asarray(candidate,float)-np.asarray(baseline,float)
    if delta.shape!=(30,) or not np.isfinite(delta).all():raise ValueError("complete_thirty_seed_pair_required")
    rng=np.random.default_rng(2026102510)
    samples=delta[rng.integers(0,30,(20000,30))].mean(1)
    lo,hi=np.quantile(samples,[(1-level)/2,(1+level)/2])
    return {"mean":float(delta.mean()),"median":float(np.median(delta)),"ci_low":float(lo),"ci_high":float(hi),
            "confidence_level":level,"wins":int((delta>1e-12).sum()),"ties":int((abs(delta)<=1e-12).sum()),
            "losses":int((delta< -1e-12).sum()),"pairs":30}


def median_cost_ratio(candidate,baseline):
    candidate,baseline=np.asarray(candidate,float),np.asarray(baseline,float)
    if candidate.shape!=baseline.shape or not np.isfinite(candidate).all() or np.any(baseline<=0):
        raise ValueError("paired_positive_costs_required")
    return float(np.median(candidate/baseline))
