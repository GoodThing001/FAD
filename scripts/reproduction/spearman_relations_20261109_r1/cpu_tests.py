"""CPU-only synthetic acceptance checks for the frozen relation models."""
from __future__ import annotations

import unittest

import numpy as np
from scipy.stats import rankdata, pearsonr

from .models import (AB_PAIRS, B_PAIRS, HELMERT, _rank_objective, _sample_pairs,
                     fit_predict_rank, fit_predict_ridge, relation_features)


class RelationModelsAcceptance(unittest.TestCase):
    def test_helmert_and_feature_order(self):
        np.testing.assert_allclose(HELMERT.mean(axis=0), 0.0, atol=1e-15)
        np.testing.assert_allclose(HELMERT.T @ HELMERT / 4, np.eye(3), atol=1e-15)
        codes = np.random.default_rng(17).integers(0, 4, size=(32, 12))
        main = HELMERT[codes]
        b = relation_features(codes, "B225")
        bx = relation_features(codes, "BX540")
        self.assertEqual(b.shape, (32, 225))
        self.assertEqual(bx.shape, (32, 540))
        np.testing.assert_array_equal(bx[:, :225], b)
        np.testing.assert_array_equal(b[:, :36], main.reshape(32, 36))
        for offset, (i, j) in enumerate(B_PAIRS + AB_PAIRS):
            expected = (main[:, i, :, None] * main[:, j, None, :]).reshape(32, 9)
            np.testing.assert_array_equal(bx[:, 36 + 9 * offset:45 + 9 * offset], expected)
        changed = codes.copy()
        changed[:, :5] = (changed[:, :5] + 1) % 4
        np.testing.assert_array_equal(relation_features(changed, "B225")[:, 36:], b[:, 36:])

    def test_train_only_scaling_ridge_and_reconstruction(self):
        rng = np.random.default_rng(31)
        x = rng.normal(size=(40, 5))
        x[:, -1] = np.sqrt(2.)
        y = -40 + 3 * x[:, 0] - 2 * x[:, 1]
        query = rng.normal(size=(9, 5))
        prediction, state = fit_predict_ridge(x, y, query, 1)
        changed, state2 = fit_predict_ridge(x, y, query + 1e5, 1)
        for key, value in state["training_statistics"].items():
            np.testing.assert_array_equal(value, state2["training_statistics"][key])
        np.testing.assert_array_equal(state["coefficients"], state2["coefficients"])
        self.assertFalse(np.array_equal(prediction, changed))
        stats = state["training_statistics"]
        self.assertEqual(stats["x_scale"][-1], 1)
        self.assertTrue(stats["constant_columns"][-1])
        expected = stats["y_mean"] + stats["y_scale"] * (
            ((query - stats["x_mean"]) / stats["x_scale"]) @ state["coefficients"]
            + state["intercept_standardized"])
        np.testing.assert_allclose(prediction, expected, rtol=0, atol=1e-12)
        train_z = (x - stats["x_mean"]) / stats["x_scale"]
        target_z = (y - stats["y_mean"]) / stats["y_scale"]
        expected_coef = np.linalg.solve(train_z.T @ train_z + np.eye(5), train_z.T @ target_z)
        np.testing.assert_allclose(state["coefficients"], expected_coef, rtol=0, atol=1e-12)

    def test_pair_sampling_excludes_ties_and_is_reproducible(self):
        y = np.array([1., 1., 2., -3., 2., 5.])
        left, right, sign, population = _sample_pairs(y, seed=53, limit=8)
        self.assertEqual(population, 13)
        self.assertEqual(len(left), 8)
        self.assertTrue(np.all(left < right))
        self.assertEqual(len(np.unique(left * len(y) + right)), 8)
        np.testing.assert_array_equal(sign, np.sign(y[left] - y[right]))
        self.assertTrue(np.isin(sign, [-1., 1.]).all())
        repeated = _sample_pairs(y, seed=53, limit=8)
        for a, b in zip((left, right, sign), repeated[:3]):
            np.testing.assert_array_equal(a, b)
        all_left, _, _, _ = _sample_pairs(y, seed=53)
        self.assertEqual(len(all_left), population)
        capped_left, capped_right, _, _ = _sample_pairs(np.arange(200.), seed=53)
        self.assertEqual(len(capped_left), 16384)
        self.assertEqual(len(np.unique(capped_left * 200 + capped_right)), 16384)

    def test_pair_gradient_finite_difference(self):
        rng = np.random.default_rng(61)
        x = rng.normal(size=(9, 5))
        y = rng.normal(size=9)
        left, right, sign, _ = _sample_pairs(y, seed=71)
        beta = rng.normal(size=5)
        reg = .01
        objective, gradient = _rank_objective(beta, x, left, right, sign, reg)
        numerical = np.empty(5)
        epsilon = 1e-6
        for j in range(5):
            plus, minus = beta.copy(), beta.copy()
            plus[j] += epsilon
            minus[j] -= epsilon
            numerical[j] = (_rank_objective(plus, x, left, right, sign, reg)[0]
                            - _rank_objective(minus, x, left, right, sign, reg)[0]) / (2 * epsilon)
        self.assertTrue(np.isfinite(objective))
        np.testing.assert_allclose(gradient, numerical, rtol=1e-5, atol=1e-7)
        pair_x = x[left] - x[right]
        expected = np.logaddexp(0., -sign * (pair_x @ beta)).mean() + .5 * reg * np.dot(beta, beta)
        self.assertAlmostEqual(objective, expected, places=12)

    def test_rank_direction_calibration_and_query_isolation(self):
        x = np.linspace(-2., 2., 60).reshape(-1, 1)
        y = -40 + 7 * x[:, 0]
        query = np.array([[-1.5], [0.0], [1.5]])
        prediction, state = fit_predict_rank(x, y, query, .01, 97)
        changed, state2 = fit_predict_rank(x, y, query + 1e4, .01, 97)
        self.assertTrue(state["optimizer"]["success"])
        self.assertTrue(np.all(np.diff(prediction) > 0))
        self.assertGreater(pearsonr(rankdata(query[:, 0]), rankdata(prediction)).statistic, .99)
        for key, value in state["training_statistics"].items():
            np.testing.assert_array_equal(value, state2["training_statistics"][key])
        np.testing.assert_array_equal(state["coefficients"], state2["coefficients"])
        self.assertEqual(state["calibration"], state2["calibration"])
        self.assertFalse(np.array_equal(prediction, changed))
        stats, calibration = state["training_statistics"], state["calibration"]
        train_prediction = calibration["intercept"] + calibration["slope"] * (
            ((x - stats["x_mean"]) / stats["x_scale"]) @ state["coefficients"])
        self.assertAlmostEqual(float(train_prediction.mean()), float(y.mean()), places=12)
        self.assertAlmostEqual(float(train_prediction.std()), float(y.std()), places=12)
        reconstructed = calibration["intercept"] + calibration["slope"] * (
            ((query - stats["x_mean"]) / stats["x_scale"]) @ state["coefficients"])
        np.testing.assert_allclose(prediction, reconstructed, rtol=0, atol=1e-12)


if __name__ == "__main__":
    unittest.main(verbosity=2)
