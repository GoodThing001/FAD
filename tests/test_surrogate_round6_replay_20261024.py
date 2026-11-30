from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.reproduction import surrogate_round6_replay_20261024_v2 as round6


def test_select_batch_never_reads_labels():
    pool = np.arange(10, 115)
    known = np.arange(10)
    scores = np.linspace(-1, 1, len(pool))
    codes = np.arange(115 * 12, dtype=np.uint16).reshape(115, 12) % 4
    for policy in ("random", "greedy", "greedy_diverse"):
        chosen = round6.select_batch(policy, pool, scores, known, codes, 71001, 1)
        assert len(chosen) == len(np.unique(chosen)) == 20
        assert set(chosen).issubset(set(pool))
        assert np.array_equal(chosen, round6.select_batch(
            policy, pool, scores, known, codes, 71001, 1))


def test_replay_return_boundary_and_refits(monkeypatch, tmp_path):
    source = pd.read_csv(round6.ROOT / "data/latest_20261021/dataset.csv")
    ordered, holdout, _ = round6.split_and_order(len(source), 71001)
    called = []

    def fake_fit(x, labels, train, targets, model_name, seed):
        called.append((len(train), labels.copy()))
        return ([np.full(len(target), float(np.mean(labels))) for target in targets],
                {"selected_feature_columns": 1, "preprocess_seconds": 0.,
                 "fit_seconds": 0., "predict_seconds": 0.})

    monkeypatch.setattr(round6, "fit_predict", fake_fit)
    codes = np.array([["ACGU".index(seq[p - 1]) for p in round6.POSITIONS]
                      for seq in source.Sequence], dtype=np.uint8)
    features = {"XGB_P12": np.zeros((len(source), 1))}
    a = round6.replay_seed(71001, source, features, codes, tmp_path / "a",
                           ("greedy",), batches=2)
    assert [n for n, _ in called] == [200, 220, 240]
    q1 = pd.read_csv(tmp_path / "a" / a[0]["query_file"]).canonical_index.to_numpy(int)
    assert np.array_equal(called[0][1], source.gbsa.to_numpy()[ordered[:200]])
    assert np.array_equal(called[1][1][-20:], source.gbsa.to_numpy()[q1])
    assert not set(q1) & set(holdout)

    # Holdout and still-unreturned pool labels cannot affect either selection.
    changed = source.copy()
    changed.loc[holdout, "gbsa"] += 1000
    future = np.setdiff1d(ordered[200:], q1)
    changed.loc[future, "gbsa"] -= 1000
    b = round6.replay_seed(71001, changed, features, codes, tmp_path / "b",
                           ("greedy",), batches=2)
    for left, right in zip(a, b):
        qa = pd.read_csv(tmp_path / "a" / left["query_file"]).canonical_index.to_numpy(int)
        qb = pd.read_csv(tmp_path / "b" / right["query_file"]).canonical_index.to_numpy(int)
        assert np.array_equal(qa, qb)
    assert a[-1]["n_queried"] == 40 and a[-1]["n_known"] == 240
