"""Paired second-round feature study with per-cell predictions and train-only preprocessing."""
from __future__ import annotations

import argparse
import hashlib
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

from scripts.reproduction.feature_round2_blocks_20261024 import build_blocks, load_reference
from scripts.reproduction.refresh_benchmark_20261021 import make_model, metrics


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, data: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def write_csv(path: Path, data: pd.DataFrame) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    data.to_csv(temporary, index=False)
    temporary.replace(path)


def split_and_distance(frame: pd.DataFrame, seed: int, phase: str,
                       design_codes: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    indices = np.arange(len(frame))
    if phase == "motif":
        groups = frame.Sequence.str[114:119].to_numpy()
        tr, te = next(GroupShuffleSplit(n_splits=1, test_size=.2,
                                        random_state=seed).split(indices, groups=groups))
        assert not (set(groups[tr]) & set(groups[te]))
    else:
        tr, te = train_test_split(indices, test_size=.2, random_state=seed)
    distance = np.rint(cdist(design_codes[te], design_codes[tr], metric="hamming").min(axis=1) * 12).astype(int)
    assert np.all(distance >= 1) and np.all(distance <= 12)
    return np.asarray(tr), np.asarray(te), distance


def fit_cell(recipe: dict, blocks: dict, target: np.ndarray, candidate_ids: np.ndarray,
             train: np.ndarray, test: np.ndarray, distance: np.ndarray, seed: int,
             phase: str, cell_dir: Path) -> dict:
    stem = f"{phase}_{seed}_{recipe['id']}"
    prediction_path = cell_dir / f"{stem}.csv"
    checkpoint_path = cell_dir / f"{stem}.json"
    if checkpoint_path.is_file():
        record = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        assert sha(prediction_path) == record["prediction_sha256"]
        return record
    start = time.perf_counter()
    parts = recipe["blocks"]
    categorical = parts == ["C12"]
    assert categorical or "C12" not in parts
    assembly_start = time.perf_counter()
    features = blocks["C12"] if categorical else np.concatenate([blocks[part] for part in parts], axis=1)
    assembly_seconds = time.perf_counter() - assembly_start
    prep_start = time.perf_counter()
    if categorical:
        x_train, x_test = features[train], features[test]
        selected = 12
    else:
        varying = np.flatnonzero(np.ptp(features[train], axis=0) > 1e-10)
        assert len(varying) > 0
        scaler = StandardScaler().fit(features[train][:, varying])
        x_train = scaler.transform(features[train][:, varying])
        x_test = scaler.transform(features[test][:, varying])
        selected = len(varying)
    preprocess_seconds = time.perf_counter() - prep_start
    model = make_model(recipe["model"], seed)
    fit_start = time.perf_counter()
    if categorical:
        model.fit(x_train, target[train], cat_features=list(range(12)))
    else:
        model.fit(x_train, target[train])
    fit_seconds = time.perf_counter() - fit_start
    predict_start = time.perf_counter()
    predicted = np.asarray(model.predict(x_test), dtype=float).reshape(-1)
    predict_seconds = time.perf_counter() - predict_start
    assert len(predicted) == len(test) and np.isfinite(predicted).all()
    prediction = pd.DataFrame({"canonical_index": test, "candidate_id": candidate_ids[test],
                               "truth": target[test], "prediction": predicted,
                               "min_train_hamming": distance})
    write_csv(prediction_path, prediction)
    record = {"seed": seed, "split": phase, "recipe_id": recipe["id"],
              "model": recipe["model"], "blocks": "+".join(parts), "target": "raw",
              "n_train": len(train), "n_test": len(test), "raw_feature_columns": features.shape[1],
              "selected_feature_columns": selected, "raw_matrix_bytes": features.nbytes,
              **metrics(target[test], predicted),
              "feature_assembly_seconds": assembly_seconds,
              "preprocess_seconds": preprocess_seconds, "fit_seconds": fit_seconds,
              "predict_seconds": predict_seconds,
              "total_seconds": time.perf_counter() - start,
              "prediction_file": prediction_path.name,
              "prediction_sha256": sha(prediction_path)}
    write_json(checkpoint_path, record)
    return record


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--nupack", default="")
    parser.add_argument("--reference-features", default="")
    parser.add_argument("--reference-validation", default="")
    parser.add_argument("--recipe-ids-file", default="")
    parser.add_argument("--phase", choices=["random", "motif"], required=True)
    parser.add_argument("--seed-start", type=int, required=True)
    parser.add_argument("--seeds", type=int, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", required=True)
    parser.add_argument("--log-dir", required=True)
    args = parser.parse_args()
    plan_path = ROOT / args.plan
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    frozen = json.loads(plan_path.with_name("FROZEN.json").read_text(encoding="utf-8"))
    assert sha(plan_path).upper() == frozen["plan_sha256"].upper()
    assert 1 <= args.workers <= plan["max_training_workers"]
    active = json.loads((ROOT / "data/active_dataset.json").read_text(encoding="utf-8"))
    assert active["dataset_id"] == plan["dataset_id"]
    data_path = ROOT / args.data
    assert args.data == plan["data"] and sha(data_path).upper() == active["sha256"].upper()
    frame = pd.read_csv(data_path)
    assert len(frame) == 2004 and frame.Sequence.is_unique and set(frame.columns) == {
        "candidate_id", "Sequence", "gbsa", "dock", "length"}
    assert frame.Sequence.str.len().eq(149).all() and np.isfinite(frame.gbsa).all()
    reference_path = ROOT / plan["reference"]
    reference = load_reference(reference_path)
    assert frame.Sequence.iloc[0] == reference["reference_sequence"]
    nupack_path = ROOT / (args.nupack or plan["nupack"])
    d_path = ROOT / (args.reference_features or plan["reference_features"])
    validation_path = ROOT / (args.reference_validation or plan["reference_validation"])
    validation = json.loads(validation_path.read_text(encoding="utf-8"))
    assert sha(reference_path) == validation["reference_sha256"]
    assert sha(nupack_path) == validation["base_features_sha256"]
    assert sha(d_path) == validation["feature_sha256"]
    recipes = plan["recipes"]
    if args.recipe_ids_file:
        ids = json.loads((ROOT / args.recipe_ids_file).read_text(encoding="utf-8"))["recipe_ids"]
        assert ids and len(ids) == len(set(ids))
        recipes = [recipe for recipe in recipes if recipe["id"] in ids]
        assert len(recipes) == len(ids)
    assert len(recipes) <= 16
    output = ROOT / args.output
    checkpoints = ROOT / args.log_dir
    cells = checkpoints / "cells"
    cells.mkdir(parents=True, exist_ok=True)
    identity = {"plan_sha256": sha(plan_path), "data_sha256": sha(data_path),
                "nupack_sha256": sha(nupack_path), "reference_features_sha256": sha(d_path),
                "reference_validation_sha256": sha(validation_path),
                "feature_source_sha256": sha(Path(__file__).with_name("feature_round2_blocks_20261024.py")),
                "training_source_sha256": sha(Path(__file__)),
                "phase": args.phase, "seeds": list(range(args.seed_start, args.seed_start + args.seeds)),
                "recipe_ids": [recipe["id"] for recipe in recipes]}
    fingerprint = checkpoints / "fingerprint.json"
    if fingerprint.is_file():
        assert json.loads(fingerprint.read_text(encoding="utf-8")) == identity
    else:
        write_json(fingerprint, identity)
    block_start = time.perf_counter()
    blocks, names = build_blocks(frame.Sequence, plan, nupack_path, reference, d_path, validation)
    write_json(checkpoints / "feature_build.json",
               {"seconds_all_blocks": time.perf_counter() - block_start,
                "block_columns": {key: len(value) for key, value in names.items()},
                "note": "N and D are loaded from previously computed NUPACK outputs; physical solve cost excluded."})
    encoded = np.array([["ACGU".index(sequence[position - 1])
                         for position in reference["mutation_positions_1based"]]
                        for sequence in frame.Sequence], dtype=np.uint8)
    rows: list[dict] = []
    target = frame.gbsa.to_numpy()
    candidate_ids = frame.candidate_id.to_numpy()
    for seed in identity["seeds"]:
        train, test, distance = split_and_distance(frame, seed, args.phase, encoded)
        split_file = checkpoints / f"split_{seed}.json"
        split_data = {"train": train.tolist(), "test": test.tolist(), "phase": args.phase}
        if split_file.is_file():
            assert json.loads(split_file.read_text(encoding="utf-8")) == split_data
        else:
            write_json(split_file, split_data)
        batch = Parallel(n_jobs=args.workers)(
            delayed(fit_cell)(recipe, blocks, target, candidate_ids, train, test, distance,
                              seed, args.phase, cells) for recipe in recipes)
        rows.extend(batch)
        write_csv(output, pd.DataFrame(rows))
        write_json(checkpoints / "progress.json",
                   {"phase": args.phase, "completed_seeds": len(rows) // len(recipes),
                    "rows": len(rows), "expected_rows": args.seeds * len(recipes), "last_seed": seed})
        print(json.dumps({"phase": args.phase, "seed": seed, "rows": len(rows),
                          "expected": args.seeds * len(recipes)}), flush=True)
    assert len(rows) == args.seeds * len(recipes)


if __name__ == "__main__":
    main()
