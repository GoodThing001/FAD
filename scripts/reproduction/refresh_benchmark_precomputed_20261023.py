"""Reuse completed fixed-baseline predictions in frozen confirmation runs."""
from __future__ import annotations

import argparse
import hashlib
import json
import runpy
import shutil
import sys
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
ORIGINAL = ROOT / "scripts/reproduction/refresh_benchmark_20261021.py"
BASELINES = [
    {"model": "RF", "features": "P", "selector": "all", "target": "raw"},
    {"model": "XGB", "features": "P", "selector": "all", "target": "raw"},
]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--precompute-source", required=True)
    parser.add_argument("--log-dir", required=True)
    parser.add_argument("--recipes", required=True)
    parser.add_argument("--phase", choices=["confirmation", "motif"], required=True)
    parser.add_argument("--seeds", type=int, required=True)
    parser.add_argument("--seed-start", type=int, required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--features", required=True)
    args, remaining = parser.parse_known_args()
    source = (ROOT / args.precompute_source).resolve()
    target = (ROOT / args.log_dir).resolve()
    assert source.parent == ROOT / "runs"
    assert target.parent.parent == ROOT / "runs" and not target.exists()
    assert (source / "DONE").is_file()
    assert args.phase in source.name
    frozen = json.loads((ROOT / args.recipes).read_text(encoding="utf-8"))["recipes"]
    assert all(recipe in frozen for recipe in BASELINES)
    fp = json.loads((source / "checkpoints/fingerprint.json").read_text(encoding="utf-8"))
    assert fp["phase"] == args.phase
    assert fp["seeds"] == list(range(args.seed_start, args.seed_start + args.seeds))
    assert fp["recipes"] == BASELINES
    assert fp["data_sha256"] == digest(ROOT / args.data)
    assert fp["features_sha256"] == digest(ROOT / args.features)
    assert fp["source_sha256"] == digest(ORIGINAL)
    assert fp["feature_source_sha256"] == digest(ROOT / "scripts/reproduction/refresh_features_20261021.py")
    metrics = pd.read_csv(source / "metrics.csv")
    assert len(metrics) == 2 * args.seeds and not metrics.duplicated(["seed", "model", "features", "selector", "target"]).any()
    target.mkdir(parents=True)
    out = target / "cells"
    out.mkdir()
    for row in metrics.itertuples(index=False):
        source_cell = source / "checkpoints/cells" / Path(row.prediction_file).with_suffix(".json")
        source_prediction = source / "checkpoints/cells" / row.prediction_file
        record = json.loads(source_cell.read_text(encoding="utf-8"))
        assert record["seed"] == row.seed
        assert record["prediction_sha256"] == row.prediction_sha256 == digest(source_prediction)
        shutil.copy2(source_prediction, out / source_prediction.name)
        shutil.copy2(source_cell, out / source_cell.name)
    (target / "PRECOMPUTE_PROVENANCE.json").write_text(json.dumps({
        "source_run_id": source.name,
        "source_manifest_sha256": digest(source / "run_manifest.json"),
        "source_fingerprint_sha256": digest(source / "checkpoints/fingerprint.json"),
        "source_metrics_sha256": digest(source / "metrics.csv"),
        "source_cells_copied": len(metrics),
    }, indent=2), encoding="utf-8")
    sys.argv = [str(ORIGINAL), "--log-dir", args.log_dir,
                "--recipes", args.recipes, "--phase", args.phase,
                "--seeds", str(args.seeds), "--seed-start", str(args.seed_start),
                "--data", args.data, "--features", args.features, *remaining]
    runpy.run_path(str(ORIGINAL), run_name="__main__")


if __name__ == "__main__":
    main()
