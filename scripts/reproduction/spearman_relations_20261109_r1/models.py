"""Frozen sequence contrasts and CPU regression/ranking models."""
from __future__ import annotations

from itertools import combinations, product
from time import perf_counter, process_time

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


BASE_ORDER = "ACGU"
B_PAIRS = tuple(combinations(range(5, 12), 2))
AB_PAIRS = tuple(product(range(5), range(5, 12)))
PAIR_LIMIT = 16384
RANK_MAXITER = 100
HELMERT = np.array([
    [np.sqrt(2.0), np.sqrt(2.0 / 3.0), 1.0 / np.sqrt(3.0)],
    [-np.sqrt(2.0), np.sqrt(2.0 / 3.0), 1.0 / np.sqrt(3.0)],
    [0.0, -2.0 * np.sqrt(2.0 / 3.0), 1.0 / np.sqrt(3.0)],
    [0.0, 0.0, -3.0 / np.sqrt(3.0)],
], dtype=np.float64)


def relation_features(codes: np.ndarray, mode: str) -> np.ndarray:
    """Encode 12 ACGU sites as main effects followed by BB and optional AB pairs.

    ``codes`` contains integers 0, 1, 2, 3 for A, C, G, U. Sites 0..4
    form A and sites 5..11 form B. Pair columns use row-major 3x3 products.
    """
    codes = np.asarray(codes)
    if codes.ndim != 2 or codes.shape[1] != 12:
        raise ValueError("Expected an n by 12 sequence code matrix")
    if codes.dtype.kind not in "iu" or np.any((codes < 0) | (codes > 3)):
        raise ValueError("Sequence codes must be integers in ACGU order, 0..3")
    if mode not in ("B225", "BX540"):
        raise ValueError("Unknown frozen representation")
    main = HELMERT[codes]
    pairs = B_PAIRS if mode == "B225" else B_PAIRS + AB_PAIRS
    pieces = [main.reshape(len(codes), 36)]
    pieces.extend((main[:, i, :, None] * main[:, j, None, :]).reshape(len(codes), 9)
                  for i, j in pairs)
    return np.concatenate(pieces, axis=1)


def _elapsed(start):
    return {"wall_seconds": perf_counter() - start[0],
            "CPU_seconds": process_time() - start[1]}


def _prepare_training(Xtr, ytr):
    x = np.asarray(Xtr, dtype=np.float64)
    y = np.asarray(ytr, dtype=np.float64)
    if x.ndim != 2 or y.ndim != 1 or len(x) != len(y) or len(y) < 2:
        raise ValueError("Expected a two-dimensional training matrix and aligned target vector")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Training inputs and targets must be finite")
    x_mean = x.mean(axis=0)
    x_std = x.std(axis=0, ddof=0)
    constant = np.ptp(x, axis=0) == 0
    x_mean[constant] = x[0, constant]
    x_std[constant] = 0.0
    x_scale = np.where(constant, 1.0, x_std)
    y_mean = float(y.mean())
    y_std = float(y.std(ddof=0))
    y_scale = 1.0 if y_std == 0 else y_std
    statistics = {"x_mean": x_mean.copy(), "x_std": x_std.copy(),
                  "x_scale": x_scale.copy(), "constant_columns": constant.copy(),
                  "y_mean": y_mean, "y_std": y_std, "y_scale": y_scale,
                  "n_train": len(y), "n_features": x.shape[1], "ddof": 0}
    return (x - x_mean) / x_scale, (y - y_mean) / y_scale, statistics


def _transform_query(Xquery, statistics):
    x = np.asarray(Xquery, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != statistics["n_features"] or not np.isfinite(x).all():
        raise ValueError("Query features must be finite and match the training schema")
    return (x - statistics["x_mean"]) / statistics["x_scale"]


def fit_predict_ridge(Xtr, ytr, Xquery, alpha):
    """Fit centered ridge on standardized train y and return original-scale means."""
    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("Ridge alpha must be positive")
    total_start = (perf_counter(), process_time())
    start = (perf_counter(), process_time())
    x, y, statistics = _prepare_training(Xtr, ytr)
    timings = {"training_preprocessing": _elapsed(start)}
    start = (perf_counter(), process_time())
    gram = x.T @ x
    gram.flat[::gram.shape[0] + 1] += float(alpha)
    coefficients = np.linalg.solve(gram, x.T @ y)
    intercept = float(y.mean() - x.mean(axis=0) @ coefficients)
    timings["solver"] = _elapsed(start)
    start = (perf_counter(), process_time())
    query = _transform_query(Xquery, statistics)
    prediction = statistics["y_mean"] + statistics["y_scale"] * (query @ coefficients + intercept)
    timings["query_transform_and_prediction"] = _elapsed(start)
    if not np.isfinite(prediction).all():
        raise ValueError("Ridge produced non-finite predictions")
    state = {"model": "ridge", "alpha": float(alpha),
             "objective": "sum_squared_standardized_y_error + alpha * squared_coefficient_norm",
             "training_statistics": statistics, "coefficients": coefficients.copy(),
             "intercept_standardized": intercept, "intercept_penalized": False,
             "prediction_formula": "y_mean + y_scale * (((X - x_mean) / x_scale) @ coefficients + intercept_standardized)",
             "timings": timings, "n_query": len(query)}
    state["timings"]["total_inclusive"] = _elapsed(total_start)
    return prediction, state


def _sample_pairs(y, seed, limit=PAIR_LIMIT):
    """Uniform sample without replacement from unordered, unequal-target train pairs."""
    y = np.asarray(y, dtype=np.float64)
    left, right = np.triu_indices(len(y), k=1)
    eligible = np.flatnonzero(y[left] != y[right])
    population_size = len(eligible)
    if population_size == 0:
        raise ValueError("Pairwise ranking requires at least two distinct training targets")
    rng = np.random.default_rng(seed)
    chosen = rng.choice(eligible, size=min(limit, population_size), replace=False)
    left, right = left[chosen], right[chosen]
    sign = np.sign(y[left] - y[right])
    return left, right, sign, population_size


def _rank_objective(coefficients, x, left, right, sign, reg):
    """Return mean logistic loss and its gradient without a pair-by-feature matrix."""
    scores = x @ coefficients
    margin = sign * (scores[left] - scores[right])
    loss = float(np.logaddexp(0.0, -margin).mean() + 0.5 * reg * (coefficients @ coefficients))
    edge_gradient = -sign * expit(-margin) / len(left)
    row_gradient = (np.bincount(left, weights=edge_gradient, minlength=len(x))
                    - np.bincount(right, weights=edge_gradient, minlength=len(x)))
    gradient = x.T @ row_gradient + reg * coefficients
    return loss, gradient


def fit_predict_rank(Xtr, ytr, Xquery, reg, seed):
    """Fit pairwise logistic ranking and calibrate its train scores to train y moments."""
    if not np.isfinite(reg) or reg <= 0:
        raise ValueError("Ranking regularization must be positive")
    total_start = (perf_counter(), process_time())
    start = (perf_counter(), process_time())
    x, y, statistics = _prepare_training(Xtr, ytr)
    timings = {"training_preprocessing": _elapsed(start)}
    start = (perf_counter(), process_time())
    left, right, sign, population_size = _sample_pairs(np.asarray(ytr, dtype=np.float64), seed)
    timings["pair_sampling"] = _elapsed(start)
    start = (perf_counter(), process_time())
    options = {"maxiter": RANK_MAXITER, "ftol": 2.220446049250313e-9, "gtol": 1e-5}
    result = minimize(_rank_objective, np.zeros(x.shape[1], dtype=np.float64),
                      args=(x, left, right, sign, float(reg)), method="L-BFGS-B",
                      jac=True, options=options)
    coefficients = np.asarray(result.x, dtype=np.float64)
    timings["solver"] = _elapsed(start)
    if not np.isfinite(coefficients).all() or not np.isfinite(result.fun):
        raise ValueError("Ranking optimization produced non-finite results")
    start = (perf_counter(), process_time())
    train_scores = x @ coefficients
    score_mean = float(train_scores.mean())
    score_std = float(train_scores.std(ddof=0))
    score_scale = 1.0 if score_std == 0 else score_std
    slope = statistics["y_std"] / score_scale
    calibration = {"source": "training_scores_and_training_targets_only",
                   "score_mean": score_mean, "score_std": score_std, "score_scale": score_scale,
                   "slope": slope, "intercept": statistics["y_mean"] - slope * score_mean,
                   "constant_scores": score_std == 0, "ddof": 0}
    timings["training_affine_calibration"] = _elapsed(start)
    start = (perf_counter(), process_time())
    query = _transform_query(Xquery, statistics)
    prediction = calibration["intercept"] + calibration["slope"] * (query @ coefficients)
    timings["query_transform_and_prediction"] = _elapsed(start)
    if not np.isfinite(prediction).all():
        raise ValueError("Ranker produced non-finite predictions")
    state = {"model": "pairwise_logistic", "reg": float(reg), "seed": int(seed),
             "objective": "mean_logistic_pair_loss + reg/2 * squared_coefficient_norm",
             "direction": "lower predicted value means lower gbsa",
             "training_statistics": statistics, "coefficients": coefficients.copy(),
             "calibration": calibration, "pair_limit": PAIR_LIMIT,
             "pair_count": len(left), "eligible_pair_population": population_size,
             "pair_left": left.copy(), "pair_right": right.copy(), "pair_sign": sign.copy(),
             "optimizer": {"method": "L-BFGS-B", "options": options,
                           "success": bool(result.success), "status": int(result.status),
                           "message": str(result.message), "iterations": int(result.nit),
                           "function_evaluations": int(result.nfev), "objective": float(result.fun),
                           "gradient_inf_norm": float(np.max(np.abs(result.jac)))},
             "prediction_formula": "calibration.intercept + calibration.slope * (((X - x_mean) / x_scale) @ coefficients)",
             "timings": timings, "n_query": len(query)}
    state["timings"]["total_inclusive"] = _elapsed(total_start)
    return prediction, state
