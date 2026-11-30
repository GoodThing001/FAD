"""Independently audit a completed 2026-10-21 benchmark run from pulled files."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.model_selection import train_test_split, GroupShuffleSplit


ROOT = Path(__file__).resolve().parents[1]
KEY = ["seed", "split", "model", "features", "selector", "target"]
METRICS = ["spearman", "mae", "rmse", "top10_recall", "best10_regret"]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_close(actual: float, expected: float, label: str) -> None:
    # CSV predictions are rounded by the writer, whereas metrics use full precision.
    tolerance = 1e-5 if label.endswith(("/mae", "/rmse")) else 1e-10
    if not np.isclose(actual, expected, rtol=0, atol=tolerance):
        raise AssertionError(f"{label}: {actual} != {expected}")


def audit(run_id: str, allow_pending: bool = False, partial_rows: int | None = None) -> dict:
    run = ROOT / "evidence" / "refresh_20261021" / "runs" / run_id
    assert run.is_dir() and (allow_pending or (run / "DONE").exists()), run_id
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    manifest = json.loads((run / "run_manifest.json").read_text(encoding="utf-8"))
    done = (json.loads((run / "DONE").read_text(encoding="utf-8"))
            if (run / "DONE").exists() else None)
    fingerprint = json.loads((run / "checkpoints" / "fingerprint.json").read_text(encoding="utf-8"))
    data_path = ROOT / config["arguments"]["data"]
    data = pd.read_csv(data_path)
    digest = sha(data_path)
    assert digest.lower() == manifest["canonical_data"]["sha256"].lower()
    assert digest.lower() == fingerprint["data_sha256"].lower()
    assert manifest["canonical_data"]["registry_match"] is True
    source_files = manifest["source_manifest"]["files"]
    for rel, expected in source_files.items():
        assert sha(ROOT / rel) == expected, rel
    parallel_configs = {
        "refresh20261023_structure_shard_21017_21023": "structure_21017_21023.json",
        "refresh20261023_structure_shard_21024_21030": "structure_21024_21030.json",
        "refresh20261023_structure_parallel_merged": "structure_merge.json",
        "refresh20261023_fixed_baseline_confirmation": "fixed_baseline_confirmation.json",
        "refresh20261023_fixed_baseline_motif": "fixed_baseline_motif.json",
    }
    if run_id in parallel_configs:
        local_config_path = (ROOT / "configs/experiments/refresh_parallel_20261023"
                             / parallel_configs[run_id])
    else:
        config_name = ("structure_recovery1" if run_id == "refresh20261021_structure_recovery1"
                       else config['arguments']['phase'])
        local_config_path = ROOT / "configs/experiments/refresh_20261021" / f"{config_name}.json"
        if not local_config_path.exists():
            local_config_path = (ROOT / "evidence/refresh_20261021/configs/experiments"
                                 / "refresh_20261021" / f"{config_name}.json")
    local_config = json.loads(local_config_path.read_text(encoding="utf-8"))
    for key in ["name", "dataset_id", "status", "entrypoint", "acceptance"]:
        assert config[key] == local_config[key], key
    for key, value in local_config["arguments"].items():
        assert config["arguments"][key] == value, key

    metrics = pd.read_csv(run / "metrics.csv")
    expected_rows = partial_rows or config["acceptance"]["expected_rows"]
    assert len(metrics) == expected_rows
    if done is not None:
        assert len(metrics) == done["metrics_rows"] == done["expected_rows"]
    assert not metrics.duplicated(KEY).any()
    cells = run / "checkpoints" / "cells"
    y = data["gbsa"].to_numpy()
    ids = data["candidate_id"].to_numpy()
    checked_splits = set()
    serialization_deltas = {metric: [] for metric in METRICS}
    boundary_ties = {"top10_recall": 0, "best10_regret": 0}
    for row in metrics.itertuples(index=False):
        seed = int(row.seed)
        if seed not in checked_splits:
            split = json.loads((run / "checkpoints" / f"split_{seed}.json").read_text(encoding="utf-8"))
            if config["arguments"]["phase"] == "motif":
                groups = data.Sequence.str[114:119].to_numpy()
                train, test = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=seed).split(data, groups=groups))
                assert not set(groups[train]) & set(groups[test])
                assert split["split"] == row.split == "motif115_119"
            else:
                train, test = train_test_split(np.arange(len(data)), test_size=.2, random_state=seed)
                assert split["split"] == row.split == "random"
            assert np.array_equal(split["train"], train) and np.array_equal(split["test"], test)
            checked_splits.add(seed)
        name = row.prediction_file
        pred_path = cells / name
        cell_path = cells / (Path(name).stem + ".json")
        assert sha(pred_path) == row.prediction_sha256
        cell = json.loads(cell_path.read_text(encoding="utf-8"))
        for key in KEY + ["prediction_sha256", "n_train", "n_test"]:
            assert cell[key] == getattr(row, key), (name, key)
        assert len(cell["selected_features"]) == row.n_selected
        pred = pd.read_csv(pred_path)
        idx = pred.canonical_index.to_numpy(dtype=int)
        assert np.array_equal(idx, test), name
        assert np.array_equal(pred.candidate_id.to_numpy(), ids[idx]), name
        assert np.allclose(pred.truth, y[idx], rtol=0, atol=1e-12), name
        t = pred.truth.to_numpy(dtype=float)
        p = pred.prediction.to_numpy(dtype=float)
        assert np.isfinite(p).all()
        rt, rp = rankdata(t), rankdata(p)
        sp = float(np.corrcoef(rt, rp)[0, 1]) if np.std(p) else 0.0
        k = max(1, int(np.ceil(len(t) * .1)))
        top = len(set(np.argsort(t)[:k]) & set(np.argsort(p)[:k])) / k
        values = [sp, float(np.abs(t-p).mean()), float(np.sqrt(np.mean((t-p)**2))), top,
                  float(np.min(t[np.argsort(p)[:10]]) - np.min(t))]
        for metric, actual in zip(METRICS, values):
            expected = getattr(row, metric)
            tolerance = 1e-5 if metric in ("spearman", "mae", "rmse") else 1e-10
            if abs(actual - expected) <= tolerance:
                continue
            if metric in ("top10_recall", "best10_regret"):
                budget = k if metric == "top10_recall" else 10
                threshold = np.partition(p, budget - 1)[budget - 1]
                fixed = np.flatnonzero(p < threshold)
                tied = np.flatnonzero(p == threshold)
                take = budget - len(fixed)
                assert 0 < take <= len(tied)
                if metric == "top10_recall":
                    true_top = set(np.argsort(t)[:k])
                    fixed_hits = len(true_top & set(fixed))
                    tied_hits = len(true_top & set(tied))
                    lower = (fixed_hits + max(0, take - (len(tied) - tied_hits))) / k
                    upper = (fixed_hits + min(take, tied_hits)) / k
                else:
                    fixed_min = float(np.min(t[fixed])) if len(fixed) else float("inf")
                    tied_truth = np.sort(t[tied])
                    lower = min(fixed_min, float(tied_truth[0])) - float(np.min(t))
                    upper = min(fixed_min, float(tied_truth[-take])) - float(np.min(t))
                if lower - 1e-10 <= expected <= upper + 1e-10:
                    boundary_ties[metric] += 1
                    serialization_deltas[metric].append(abs(actual - expected))
                    continue
            raise AssertionError(f"{name}/{metric}: {actual} != {expected}")
    recipes_per_seed = len(fingerprint["recipes"])
    assert expected_rows % recipes_per_seed == 0
    expected_seeds = expected_rows // recipes_per_seed
    assert checked_splits == set(fingerprint["seeds"][:expected_seeds])
    assert len(checked_splits) == expected_seeds
    recovered_cells = 0
    if run_id == "refresh20261021_structure_recovery1":
        old = ROOT / "evidence/refresh_20261021/runs/refresh20261021_structure"
        provenance = json.loads((run / "checkpoints/RECOVERY_PROVENANCE.json").read_text(encoding="utf-8"))
        assert provenance['source_run_id'] == old.name
        assert provenance['completed_metric_rows_imported'] == 640
        assert sha(old / "run_manifest.json") == provenance['source_manifest_sha256']
        assert sha(old / "checkpoints/fingerprint.json") == provenance['source_fingerprint_sha256']
        assert json.loads((old / "checkpoints/fingerprint.json").read_text(encoding="utf-8")) == fingerprint
        for original in (old / "checkpoints/cells").glob("*.json"):
            copied = run / "checkpoints/cells" / original.name
            assert copied.exists() and sha(copied) == sha(original)
            assert sha(copied.with_suffix('.csv')) == sha(original.with_suffix('.csv'))
            recovered_cells += 1
        assert recovered_cells == provenance['cell_prediction_hashes_verified']
    return {"run_id": run_id, "status": "PASS_PARTIAL" if partial_rows else "PASS", "done_marker_present": done is not None,
            "data_sha256": digest,
            "prediction_files": len(metrics), "exact_splits": len(checked_splits),
            "source_files_sha256_verified": len(source_files), "metrics_recomputed": METRICS,
            "recovered_cells_reverified": recovered_cells,
            "serialized_prediction_boundary_ties": boundary_ties,
            "max_boundary_tie_delta": {k: max(v, default=0.0) for k, v in serialization_deltas.items()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run_id")
    parser.add_argument("--allow-pending", action="store_true")
    parser.add_argument("--partial-rows", type=int, default=None)
    args = parser.parse_args()
    result = audit(args.run_id, allow_pending=args.allow_pending, partial_rows=args.partial_rows)
    report = ROOT / "reports" / "dataset_refresh_20261021" / f"{args.run_id}_prediction_audit.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))
