"""Contracts specific to feedback versus frozen-order replay."""
from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.reproduction import surrogate_round7_feedback_20261024_v2 as replay

choose = replay.choose


def test_static_order_ignores_returned_labels():
    p0 = np.arange(1403)
    scores = np.linspace(0, 1, len(p0))
    fixed = p0[np.lexsort((p0, np.round(scores, 12)))]
    chosen = []
    labels = np.zeros(1403)
    for batch in range(1, 6):
        pool = p0[~np.isin(p0, chosen)]
        current = choose("C_xgb_static", pool, scores, 81001, batch, fixed)
        labels[current] = 10**batch
        chosen.extend(current)
    assert chosen == list(range(100))
    labels[:] = -1000
    for batch in range(1, 6):
        pool = p0[~np.isin(p0, chosen[:20 * (batch - 1)])]
        assert choose("C_xgb_static", pool, scores, 81001, batch, fixed).tolist() == list(
            range(20 * (batch - 1), 20 * batch))


def test_greedy_and_random_use_current_pool_and_budget():
    pool = np.arange(100, 200)
    scores = np.arange(100)[::-1].astype(float)
    greedy = choose("B_xgb_dynamic", pool, scores, 81001, 1)
    assert greedy.tolist() == list(range(199, 179, -1))
    random = choose("A_random", pool, None, 81001, 1)
    assert len(random) == len(np.unique(random)) == 20
    assert set(random).issubset(set(pool))


def test_static_queries_ignore_returned_and_holdout_labels_while_dynamic_refits(tmp_path, monkeypatch):
    rng = np.random.default_rng(25)
    frame = pd.DataFrame({"candidate_id": [f"c{i}" for i in range(2004)],
                          "Sequence": ["A" * 149] * 2004,
                          "gbsa": rng.normal(size=2004)})
    x = {"P12": rng.normal(size=(2004, 3)), "P": rng.normal(size=(2004, 3))}
    codes = rng.integers(0, 4, size=(2004, 12), dtype=np.uint8)
    fit_sizes = []

    def fake_fit(matrix, labels, train, targets, model, seed):
        fit_sizes.append(len(train))
        predictions = [matrix[idx, 0] + labels.mean() * matrix[idx, 1]
                       for idx in targets]
        return predictions, {"preprocess_seconds": 0., "fit_seconds": 0.,
                             "predict_seconds": 0.}

    monkeypatch.setattr(replay, "fit_predict", fake_fit)
    cells1 = tmp_path / "original"
    original = replay.replay_seed(81001, frame, x, codes, cells1,
                                  ("B_xgb_dynamic", "C_xgb_static"))
    assert fit_sizes.count(200) == 1  # shared initial XGB fit
    assert fit_sizes.count(300) == 3  # B post-return, B and C final evaluators
    first = pd.read_csv(cells1 / "replay_81001_C_xgb_static_1_queries.csv")
    _, holdout, _ = replay.split_and_order(2004, 81001)
    altered = frame.copy()
    altered.loc[first.canonical_index, "gbsa"] += 10000
    altered.loc[holdout, "gbsa"] -= 10000
    cells2 = tmp_path / "altered"
    changed = replay.replay_seed(81001, altered, x, codes, cells2,
                                 ("C_xgb_static",))
    for batch in range(1, 6):
        before = pd.read_csv(cells1 / f"replay_81001_C_xgb_static_{batch}_queries.csv")
        after = pd.read_csv(cells2 / f"replay_81001_C_xgb_static_{batch}_queries.csv")
        assert before.canonical_index.tolist() == after.canonical_index.tolist()
    assert len(original) == 10 and len(changed) == 5
