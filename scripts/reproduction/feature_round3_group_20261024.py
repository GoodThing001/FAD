"""Fold-internal E1 pair selection with fixed first-round regressors."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.spatial.distance import cdist
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.preprocessing import StandardScaler

from scripts.reproduction.refresh_benchmark_20261021 import make_model, metrics, spearman
from scripts.reproduction.refresh_features_20261021 import POSITIONS, sequence_blocks


def atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def blocks_from_sequences(sequences: pd.Series) -> dict[str, np.ndarray]:
    blocks, _ = sequence_blocks(sequences)
    blocks["P12"] = blocks["P"].reshape(len(sequences), 149, 4)[:,
                              np.asarray(POSITIONS) - 1, :].reshape(len(sequences), 48)
    pairs = list(itertools.combinations(POSITIONS, 2))
    first = [(i, p, q) for i, (p, q) in enumerate(pairs) if q <= 119]
    assert len(first) == 10
    e = blocks["E"].reshape(len(sequences), 66, 16)
    blocks["E1"] = e[:, [i for i, _, _ in first], :].reshape(len(sequences), 160)
    for ordinal, (_, p, q) in enumerate(first):
        blocks[f"G_{p}_{q}"] = blocks["E1"][:, ordinal * 16:(ordinal + 1) * 16]
    assert blocks["P"].shape[1] == 596 and blocks["K"].shape[1] == 84
    assert blocks["E"].shape[1] == 1056
    return blocks


def outer_split(frame: pd.DataFrame, seed: int, phase: str,
                design_codes: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    all_indices = np.arange(len(frame))
    if phase == "motif":
        groups = frame.Sequence.str[114:119].to_numpy()
        train, test = next(GroupShuffleSplit(n_splits=1, test_size=.2,
                                             random_state=seed).split(all_indices, groups=groups))
        assert not set(groups[train]) & set(groups[test])
    else:
        train, test = train_test_split(all_indices, test_size=.2, random_state=seed)
    distance = np.rint(cdist(design_codes[test], design_codes[train],
                             metric="hamming").min(axis=1) * 12).astype(int)
    return np.asarray(train), np.asarray(test), distance


def inner_splits(frame: pd.DataFrame, outer_train: np.ndarray, seed: int,
                 phase: str, count: int = 2) -> list[tuple[np.ndarray, np.ndarray]]:
    result = []
    groups = frame.Sequence.str[114:119].to_numpy()
    for index in range(count):
        inner_seed = seed * 10 + index + 1
        if phase == "motif":
            local_train, local_valid = next(GroupShuffleSplit(
                n_splits=1, test_size=.2, random_state=inner_seed).split(
                    outer_train, groups=groups[outer_train]))
            train, valid = outer_train[local_train], outer_train[local_valid]
            assert not set(groups[train]) & set(groups[valid])
        else:
            train, valid = train_test_split(outer_train, test_size=.2,
                                           random_state=inner_seed)
        assert not set(train) & set(valid)
        result.append((np.asarray(train), np.asarray(valid)))
    return result


def fit_predict(x: np.ndarray, target: np.ndarray, train: np.ndarray,
                test: np.ndarray, model_name: str, seed: int) -> tuple[np.ndarray, dict]:
    prep_start = time.perf_counter()
    varying = np.flatnonzero(np.ptp(x[train], axis=0) > 1e-10)
    assert len(varying) > 0
    scaler = StandardScaler().fit(x[train][:, varying])
    x_train = scaler.transform(x[train][:, varying])
    x_test = scaler.transform(x[test][:, varying])
    prep = time.perf_counter() - prep_start
    model = make_model(model_name, seed)
    fit_start = time.perf_counter()
    model.fit(x_train, target[train])
    fit = time.perf_counter() - fit_start
    predict_start = time.perf_counter()
    prediction = np.asarray(model.predict(x_test), dtype=float).reshape(-1)
    predict = time.perf_counter() - predict_start
    assert len(prediction) == len(test) and np.isfinite(prediction).all()
    return prediction, {"selected_feature_columns": len(varying),
                        "preprocess_seconds": prep, "fit_seconds": fit,
                        "predict_seconds": predict}


def selected_groups(frame: pd.DataFrame, blocks: dict[str, np.ndarray],
                    target: np.ndarray, train: np.ndarray, seed: int,
                    phase: str, path: Path, inner_count: int) -> tuple[list[str], dict]:
    if path.is_file():
        saved = json.loads(path.read_text(encoding="utf-8"))
        assert saved["outer_seed"] == seed and saved["phase"] == phase
        assert saved["outer_train"] == train.tolist()
        return saved["selected_two"], saved
    start = time.perf_counter()
    splits = inner_splits(frame, train, seed, phase, inner_count)
    groups = [f"G_{p}_{q}" for p, q in itertools.combinations(range(115, 120), 2)]
    scores: dict[str, dict[str, object]] = {}

    def evaluate(names: tuple[str, ...]) -> float:
        key = "+".join(names) or "P12"
        x = np.concatenate([blocks["P12"], *(blocks[name] for name in names)], axis=1)
        values = []
        for inner_train, inner_valid in splits:
            prediction, _ = fit_predict(x, target, inner_train, inner_valid, "XGB", seed)
            values.append(spearman(target[inner_valid], prediction))
        scores[key] = {"mean_spearman": float(np.mean(values)),
                       "per_inner_split": [float(value) for value in values]}
        return float(np.mean(values))

    evaluate(())
    for group in groups:
        evaluate((group,))
    first = max(groups, key=lambda group: (scores[group]["mean_spearman"], -groups.index(group)))
    for group in groups:
        if group != first:
            evaluate((first, group))
    second = max((group for group in groups if group != first),
                 key=lambda group: (scores[first + "+" + group]["mean_spearman"],
                                    -groups.index(group)))
    chosen = [first, second]
    record = {"outer_seed": seed, "phase": phase, "outer_train": train.tolist(),
              "inner_splits": [{"train": tr.tolist(), "valid": va.tolist()}
                               for tr, va in splits],
              "scores": scores, "selected_one": [first], "selected_two": chosen,
              "selection_seconds": time.perf_counter() - start,
              "evaluated_inner_fits": inner_count * len(scores)}
    atomic_json(path, record)
    return chosen, record


def one_seed(seed: int, phase: str, frame: pd.DataFrame,
             blocks: dict[str, np.ndarray], codes: np.ndarray,
             recipes: list[dict], cells: Path, inner_count: int) -> list[dict]:
    target = frame.gbsa.to_numpy(dtype=float)
    train, test, distance = outer_split(frame, seed, phase, codes)
    split_path = cells.parent / f"split_{seed}.json"
    split_record = {"phase": phase, "train": train.tolist(), "test": test.tolist()}
    if split_path.is_file():
        assert json.loads(split_path.read_text(encoding="utf-8")) == split_record
    else:
        atomic_json(split_path, split_record)
    selection_path = cells.parent / f"selection_{seed}.json"
    group_recipes = {r["id"] for r in recipes} & {"S01", "S02"}
    chosen: list[str] = []
    selection = None
    if group_recipes:
        chosen, selection = selected_groups(frame, blocks, target, train, seed, phase,
                                            selection_path, inner_count)
    rows = []
    for recipe in recipes:
        recipe_id = recipe["id"]
        record_path = cells / f"{phase}_{seed}_{recipe_id}.json"
        if record_path.is_file():
            rows.append(json.loads(record_path.read_text(encoding="utf-8")))
            continue
        begin = time.perf_counter()
        parts = recipe["blocks"]
        selected = chosen[:1] if recipe_id == "S01" else chosen if recipe_id == "S02" else []
        actual = [part for part in parts if not part.startswith("selected_")] + selected
        assembly_start = time.perf_counter()
        x = np.concatenate([blocks[part] for part in actual], axis=1)
        assembly_seconds = time.perf_counter() - assembly_start
        prediction, costs = fit_predict(x, target, train, test, recipe["model"], seed)
        prediction_frame = pd.DataFrame({"canonical_index": test,
                                         "candidate_id": frame.candidate_id.to_numpy()[test],
                                         "truth": target[test], "prediction": prediction,
                                         "min_train_hamming": distance})
        prediction_file = f"{phase}_{seed}_{recipe_id}.csv"
        atomic_csv(cells / prediction_file, prediction_frame)
        row = {"seed": seed, "split": phase, "recipe_id": recipe_id,
               "model": recipe["model"], "blocks": "+".join(actual),
               "selected_groups": "+".join(selected), "target": "raw",
               "n_train": len(train), "n_test": len(test),
               "raw_feature_columns": x.shape[1],
               "raw_matrix_bytes": x.nbytes,
               "feature_assembly_seconds": assembly_seconds,
               "group_selection_seconds": selection["selection_seconds"] if selection and selected else 0.0,
               **costs, **metrics(target[test], prediction),
               "total_seconds": time.perf_counter() - begin +
               (selection["selection_seconds"] if selection and selected else 0.0),
               "prediction_file": prediction_file}
        atomic_json(record_path, row)
        rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--phase", choices=["random", "motif"], required=True)
    parser.add_argument("--seed-start", type=int, required=True)
    parser.add_argument("--seeds", type=int, required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--recipe-ids-file", default="")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output", required=True)
    parser.add_argument("--log-dir", required=True)
    args = parser.parse_args()
    plan_path = ROOT / args.plan
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    frozen = json.loads(plan_path.with_name("FROZEN.json").read_text(encoding="utf-8"))
    assert hashlib.sha256(plan_path.read_bytes()).hexdigest() == frozen["plan_sha256"]
    assert args.data == plan["data"] and 1 <= args.workers <= plan["max_training_workers"]
    expected = (plan["seeds"]["development_motif"] if args.phase == "motif" else
                plan["seeds"]["conditional_confirmation_random"] if args.seeds == 100 else
                plan["seeds"]["development_random"])
    assert ({"start": args.seed_start, "count": args.seeds} == expected or
            (args.smoke and args.phase == "random" and args.seed_start == 41001
             and args.seeds == 1))
    frame = pd.read_csv(ROOT / args.data)
    assert len(frame) == 2004 and frame.Sequence.is_unique
    assert frame.Sequence.str.len().eq(149).all() and np.isfinite(frame.gbsa).all()
    reference = json.loads((ROOT / plan["reference"]).read_text(encoding="utf-8"))
    assert frame.Sequence.iloc[0] == reference["reference_sequence"]
    assert reference["mutation_positions_1based"] == POSITIONS
    recipes = plan["recipes"]
    if args.recipe_ids_file:
        requested = json.loads((ROOT / args.recipe_ids_file).read_text(encoding="utf-8"))["recipe_ids"]
        assert requested and len(set(requested)) == len(requested)
        recipes = [recipe for recipe in recipes if recipe["id"] in requested]
        assert len(recipes) == len(requested)
    cells = ROOT / args.log_dir / "cells"
    cells.mkdir(parents=True, exist_ok=True)
    blocks = blocks_from_sequences(frame.Sequence)
    codes = np.array([["ACGU".index(seq[p - 1]) for p in POSITIONS]
                      for seq in frame.Sequence], dtype=np.uint8)
    all_rows = []
    seeds = list(range(args.seed_start, args.seed_start + args.seeds))
    for offset in range(0, len(seeds), args.workers):
        batch = Parallel(n_jobs=args.workers)(
            delayed(one_seed)(seed, args.phase, frame, blocks, codes, recipes,
                              cells, plan["group_selection"]["inner_splits"])
            for seed in seeds[offset:offset + args.workers])
        all_rows.extend(row for rows in batch for row in rows)
        atomic_csv(ROOT / args.output, pd.DataFrame(all_rows))
        atomic_json(cells.parent / "progress.json",
                    {"phase": args.phase, "completed_seeds": len(batch) + offset,
                     "rows": len(all_rows), "expected_rows": args.seeds * len(recipes)})
        print(json.dumps({"phase": args.phase, "completed_seeds": offset + len(batch),
                          "rows": len(all_rows)}), flush=True)
    assert len(all_rows) == args.seeds * len(recipes)


if __name__ == "__main__":
    main()
