"""Sequence-only models for the frozen interaction and fragment-kernel comparison."""
from __future__ import annotations

import itertools
import time
from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist
from sklearn.preprocessing import StandardScaler


BASES = "ACGU"
POSITIONS = (115, 116, 117, 118, 119, 133, 134, 135, 136, 137, 138, 139)


def design_codes(sequences) -> np.ndarray:
    return np.asarray([[BASES.index(s[p - 1]) for p in POSITIONS]
                       for s in sequences], dtype=np.uint8)


def group_features(codes: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
    non_a = np.eye(4, dtype=np.float64)[codes][:, :, 1:]
    columns = []
    groups = []
    for site in range(12):
        start = len(columns)
        columns.extend(non_a[:, site, j] for j in range(3))
        groups.append(np.arange(start, len(columns)))
    for left, right in itertools.combinations(range(12), 2):
        start = len(columns)
        columns.extend(non_a[:, left, a] * non_a[:, right, b]
                       for a in range(3) for b in range(3))
        groups.append(np.arange(start, len(columns)))
    x = np.column_stack(columns)
    assert x.shape[1] == 630 and len(groups) == 78
    return x, groups


@dataclass
class GroupProblem:
    x: np.ndarray
    active: np.ndarray
    scaler: StandardScaler
    y_mean: float
    gram: np.ndarray
    xy: np.ndarray
    y_norm: float
    groups: list[np.ndarray]
    main_groups: int
    n: int
    lipschitz: float


def prepare_group(x: np.ndarray, groups: list[np.ndarray], y: np.ndarray,
                  train: np.ndarray) -> GroupProblem:
    train_x = x[train]
    active = np.flatnonzero(np.ptp(train_x, axis=0) > 0)
    if not len(active):
        raise ValueError("no variable group features")
    scaler = StandardScaler().fit(train_x[:, active])
    standardized = np.ascontiguousarray(scaler.transform(train_x[:, active]))
    mean = float(np.mean(y[train]))
    centered = np.asarray(y[train] - mean, dtype=np.float64)
    gram = standardized.T @ standardized / len(train)
    xy = standardized.T @ centered / len(train)
    mapped = np.full(x.shape[1], -1, dtype=np.int32)
    mapped[active] = np.arange(len(active))
    current_groups = [mapped[group][mapped[group] >= 0] for group in groups]
    lipschitz = float(np.linalg.eigvalsh(gram)[-1])
    if lipschitz <= 0:
        raise ValueError("nonpositive group design curvature")
    return GroupProblem(standardized, active, scaler, mean, gram, xy,
                        float(centered @ centered / (2 * len(train))),
                        current_groups, 12, len(train), lipschitz)


def _group_weights(problem: GroupProblem, q: int) -> np.ndarray:
    return np.asarray([np.sqrt(len(group)) * (1 if i < problem.main_groups else q)
                       if len(group) else 0.0
                       for i, group in enumerate(problem.groups)])


def group_lambda_max(problem: GroupProblem, q: int) -> float:
    weights = _group_weights(problem, q)
    values = [np.linalg.norm(problem.xy[group]) / weight
              for group, weight in zip(problem.groups, weights) if len(group)]
    return float(max(values))


def solve_group(problem: GroupProblem, ratio: float, q: int,
                max_iter: int = 1500, tolerance: float = 1e-6) -> tuple[np.ndarray, dict]:
    lam = ratio * group_lambda_max(problem, q)
    weights = _group_weights(problem, q)
    gram, xy = problem.gram, problem.xy
    beta = np.zeros(len(xy), dtype=np.float64)
    extrapolated = beta.copy()
    momentum = 1.0
    lipschitz = problem.lipschitz
    last_objective = problem.y_norm

    def objective(coef: np.ndarray) -> float:
        smooth = problem.y_norm + 0.5 * coef @ gram @ coef - xy @ coef
        penalty = lam * sum(weight * np.linalg.norm(coef[group])
                            for group, weight in zip(problem.groups, weights) if len(group))
        return float(smooth + penalty)

    def proximal_step(point: np.ndarray) -> np.ndarray:
        nonlocal lipschitz
        gradient = gram @ point - xy
        smooth_point = problem.y_norm + 0.5 * point @ gram @ point - xy @ point
        while True:
            candidate = point - gradient / lipschitz
            for group, weight in zip(problem.groups, weights):
                if not len(group):
                    continue
                norm = np.linalg.norm(candidate[group])
                candidate[group] *= max(0.0, 1.0 - lam * weight / (lipschitz * norm)) if norm else 0.0
            difference = candidate - point
            smooth_candidate = problem.y_norm + 0.5 * candidate @ gram @ candidate - xy @ candidate
            majorizer = smooth_point + gradient @ difference + 0.5 * lipschitz * (difference @ difference)
            if smooth_candidate <= majorizer + 1e-10:
                return candidate
            lipschitz *= 2.0

    for iteration in range(1, max_iter + 1):
        candidate = proximal_step(extrapolated)
        value = objective(candidate)
        if value > last_objective + 1e-12:
            extrapolated = beta.copy()
            momentum = 1.0
            candidate = proximal_step(extrapolated)
            value = objective(candidate)
        relative_change = abs(last_objective - value) / max(1.0, abs(last_objective))
        old_beta = beta
        beta = candidate
        if relative_change <= tolerance and iteration > 1:
            return beta, {"converged": True, "iterations": iteration,
                          "objective": value, "lambda": lam}
        next_momentum = (1.0 + np.sqrt(1.0 + 4.0 * momentum**2)) / 2.0
        extrapolated = beta + (momentum - 1.0) / next_momentum * (beta - old_beta)
        momentum = next_momentum
        last_objective = value
    return beta, {"converged": False, "iterations": max_iter,
                  "objective": last_objective, "lambda": lam}


def predict_group(problem: GroupProblem, beta: np.ndarray,
                  x: np.ndarray, target: np.ndarray) -> np.ndarray:
    scaled = problem.scaler.transform(x[target][:, problem.active])
    return problem.y_mean + scaled @ beta


def fragment_kernel(a: np.ndarray, b: np.ndarray, gamma: int,
                    combination: str) -> np.ndarray:
    first = np.exp(-gamma * cdist(a[:, :5], b[:, :5], metric="hamming"))
    second = np.exp(-gamma * cdist(a[:, 5:], b[:, 5:], metric="hamming"))
    if combination == "additive":
        return (first + second) / 2.0
    if combination == "product":
        return first * second
    raise ValueError(combination)


def kernel_predict(codes: np.ndarray, y: np.ndarray, train: np.ndarray,
                   target: np.ndarray, gamma: int, combination: str,
                   ridge_lambda: float, return_timing: bool = False):
    kernel = fragment_kernel(codes[train], codes[train], gamma, combination)
    kernel.flat[::len(train) + 1] += len(train) * ridge_lambda
    mean = float(np.mean(y[train]))
    alpha = cho_solve(cho_factor(kernel, lower=True, check_finite=False),
                      y[train] - mean, check_finite=False)
    started = time.perf_counter()
    cross = fragment_kernel(codes[target], codes[train], gamma, combination)
    prediction = mean + cross @ alpha
    seconds = time.perf_counter() - started
    return (prediction, seconds) if return_timing else prediction


def fm_predict(x: np.ndarray, y: np.ndarray, train: np.ndarray,
               target: np.ndarray, rank: int, l2: float, seed: int,
               epochs: int = 200, batch_size: int = 256,
               return_timing: bool = False):
    x_train = np.asarray(x[train], dtype=np.float64)
    x_target = np.asarray(x[target], dtype=np.float64)
    mean = float(np.mean(y[train]))
    scale = float(np.std(y[train]))
    if scale <= 0:
        raise ValueError("constant training target")
    target_y = np.asarray((y[train] - mean) / scale, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n, features = x_train.shape
    w = np.zeros(features)
    factors = rng.normal(0, 0.01, size=(features, rank))
    intercept = 0.0
    parameters = [w, factors, np.array([intercept])]
    first = [np.zeros_like(parameter) for parameter in parameters]
    second = [np.zeros_like(parameter) for parameter in parameters]
    step = 0
    for _ in range(epochs):
        for batch in np.array_split(rng.permutation(n), max(1, int(np.ceil(n / batch_size)))):
            xb = x_train[batch]
            yb = target_y[batch]
            projected = xb @ parameters[1]
            interaction = 0.5 * np.sum(projected**2 - (xb**2) @ (parameters[1]**2), axis=1)
            predicted = parameters[2][0] + xb @ parameters[0] + interaction
            error = predicted - yb
            factor_gradient = (2.0 / len(batch)) * (
                xb.T @ (error[:, None] * projected)
                - parameters[1] * ((xb**2).T @ error)[:, None]) + 2.0 * l2 * parameters[1]
            gradients = [(2.0 / len(batch)) * xb.T @ error + 2.0 * l2 * parameters[0],
                         factor_gradient,
                         np.array([2.0 * np.mean(error)])]
            step += 1
            for index, gradient in enumerate(gradients):
                first[index] *= 0.9
                first[index] += 0.1 * gradient
                second[index] *= 0.999
                second[index] += 0.001 * gradient**2
                parameters[index] -= 0.01 * (first[index] / (1.0 - 0.9**step)) / (
                    np.sqrt(second[index] / (1.0 - 0.999**step)) + 1e-8)
    started = time.perf_counter()
    projected = x_target @ parameters[1]
    interaction = 0.5 * np.sum(projected**2 - (x_target**2) @ (parameters[1]**2), axis=1)
    prediction = parameters[2][0] + x_target @ parameters[0] + interaction
    result = mean + scale * prediction
    seconds = time.perf_counter() - started
    return (result, seconds) if return_timing else result
