"""Contracts for interaction models and frozen inner selection."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.reproduction import spearman_round8_experiment_20261025 as experiment
from scripts.reproduction.spearman_round8_models_20261025 import (
    design_codes, fm_predict, fragment_kernel, group_features, kernel_predict,
    predict_group, prepare_group, solve_group,
)


PLAN = json.loads((Path(__file__).resolve().parents[1] /
                   "configs/experiments/spearman_round8_20261024/frozen_plan.json").read_text())


def examples(n: int = 80):
    rng = np.random.default_rng(44)
    codes = rng.integers(0, 4, (n, 12), dtype=np.uint8)
    template = list("A" * 149)
    sequences = []
    for row in codes:
        sequence = template.copy()
        for position, code in zip(PLAN["input_positions_1_based"], row):
            sequence[position - 1] = "ACGU"[code]
        sequences.append("".join(sequence))
    y = 2 * (codes[:, 0] == 2) - (codes[:, 5] == 1) + rng.normal(0, 0.1, n)
    return sequences, codes, y


def test_three_model_predictions_ignore_test_labels():
    sequence, codes, y = examples()
    assert np.array_equal(design_codes(sequence), codes)
    group_x, groups = group_features(codes)
    train, test = np.arange(60), np.arange(60, 80)
    problem = prepare_group(group_x, groups, y, train)
    coefficients, status = solve_group(problem, 0.1, 1)
    assert status["converged"]
    group_prediction = predict_group(problem, coefficients, group_x, test)
    kernel_prediction = kernel_predict(codes, y, train, test, 1, "additive", .01)
    fm_x = np.eye(4)[codes].reshape(len(codes), 48)
    fm_prediction = fm_predict(fm_x, y, train, test, 4, .001, 17, epochs=8)
    changed = y.copy()
    changed[test] += 1000
    changed_problem = prepare_group(group_x, groups, changed, train)
    changed_coefficients, _ = solve_group(changed_problem, 0.1, 1)
    assert np.allclose(group_prediction, predict_group(changed_problem, changed_coefficients, group_x, test))
    assert np.allclose(kernel_prediction, kernel_predict(codes, changed, train, test, 1, "additive", .01))
    assert np.allclose(fm_prediction, fm_predict(fm_x, changed, train, test, 4, .001, 17, epochs=8))


def test_group_nonconvergence_is_failed_grid_cell(monkeypatch):
    sequence, codes, y = examples(30)
    frame = pd.DataFrame({"Sequence": sequence, "gbsa": y})
    folds = experiment.inner_folds(frame, np.arange(24), 91001, "random")
    x, groups = group_features(codes)
    actual = experiment._family_fit

    def one_failure(family, setting, *args):
        if setting["ratio"] == 0.01 and setting["q"] == 1:
            raise RuntimeError("group_solver_nonconverged")
        return actual(family, setting, *args)

    monkeypatch.setattr(experiment, "_family_fit", one_failure)
    selected = experiment.select_family(frame, x, groups, y, np.arange(24), folds,
                                         "G_GROUP", PLAN, 91001)
    assert selected["status"] == "FAILED"
    assert len(selected["grid"]) == 6
    assert selected["grid"][0]["folds"][0]["status"] == "FAILED"
    assert "chosen_index" not in selected


def test_fragment_kernel_and_cost_contract():
    _, codes, _ = examples(10)
    for combination in ("additive", "product"):
        matrix = fragment_kernel(codes, codes, 3, combination)
        assert np.allclose(matrix, matrix.T)
        assert np.allclose(np.diag(matrix), 1)
        assert np.linalg.eigvalsh(matrix).min() > -1e-8
    candidate = np.array([8.0, 30.0, 4.0])
    fusion = np.array([2.0, 10.0, 4.0])
    assert np.median(candidate / fusion) == 3.0
    assert np.median(candidate) / np.median(fusion) == 2.0
