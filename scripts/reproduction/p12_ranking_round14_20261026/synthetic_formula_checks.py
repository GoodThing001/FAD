"""Synthetic arrays only: no data, splits, torch, model, fitting or timing."""
from __future__ import annotations

import json
import sys
import numpy as np

from .objectives import ranknet_array, valid_pairs
from .spec import PARAMETERS, FORWARD_DENSE_MAC_PER_ROW, call_budget


def check_formulas():
    y = np.array([-3.0, 1.0, 4.0])
    scores = np.array([-1.0, 0.0, 2.0])
    good = ranknet_array(scores, y)
    bad = ranknet_array(-scores, y)
    permutation = np.array([2, 0, 1])
    checks = {
        "correct_lower_score_direction": good["loss"] < bad["loss"],
        "simultaneous_permutation_invariant": np.isclose(
            good["loss"], ranknet_array(scores[permutation], y[permutation])["loss"]),
        "score_offset_invariant": np.isclose(
            good["loss"], ranknet_array(scores+100.0, y)["loss"]),
        "exact_ties_excluded": ranknet_array([0, 1, 2], [1, 1, 2])["valid_pairs"] == 2,
        "near_ties_not_rounded": ranknet_array([0, 1], [1, 1+1e-13])["valid_pairs"] == 1,
        "all_tie_zero_data_loss": ranknet_array([1, 2], [4, 4]) == {
            "loss": 0.0, "valid_pairs": 0, "possible_pairs": 1},
        "single_row_no_pairs": ranknet_array([0], [1])["valid_pairs"] == 0,
        "large_margin_finite": np.isfinite(ranknet_array([1000, -1000], [0, 1])["loss"]),
    }
    left, right, _ = valid_pairs(np.arange(128, dtype=np.float64))
    checks["batch_boundary_unique_unordered_8128"] = bool(
        len(left) == 8128 and np.all(left < right) and left.min() == 0
        and right.max() == 127 and len(set(zip(left.tolist(), right.tolist()))) == 8128)
    epsilon = 1e-6
    derivative = (ranknet_array([epsilon, 1], [0, 1])["loss"]
                  - ranknet_array([-epsilon, 1], [0, 1])["loss"])/(2*epsilon)
    checks["worsening_preferred_score_increases_loss"] = derivative > 0
    checks["parameter_formula_14593"] = PARAMETERS == 14593
    checks["dense_mac_formula_14400"] = FORWARD_DENSE_MAC_PER_ROW == 14400
    budget = call_budget()
    checks["development_call_arithmetic"] = (
        budget["mlp_total_fits"] == 1716 and budget["mlp_predict_calls"] == 1728
        and budget["tabicl_contexts"] == 66 and budget["tabicl_logical_views"] == 576)
    return {"status": "DRAFT_FOR_REVIEW_NO_RUN", "scope": "synthetic NumPy formulas only",
            "checks": {key: bool(value) for key, value in checks.items()},
            "values": {"ordered_loss": good["loss"], "reversed_loss": bad["loss"],
                       "finite_difference_dloss_dpreferred_score": float(derivative)},
            "not_evaluated": ["torch autograd", "network construction/forward/fit",
                              "real-label metrics", "runtime/memory", "experiment acceptance"]}


if __name__ == "__main__":
    result = check_formulas()
    print(json.dumps(result, ensure_ascii=False, indent=2))
    sys.exit(0 if all(result["checks"].values()) else 1)
