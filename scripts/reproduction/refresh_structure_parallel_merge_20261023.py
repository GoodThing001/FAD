"""Assemble disjoint, audited structure seed shards into one frozen benchmark run."""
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
SOURCES = (
    ("refresh20261021_structure_recovery1", range(21001, 21017), False),
    ("refresh20261023_structure_shard_21017_21023", range(21017, 21024), True),
    ("refresh20261023_structure_shard_21024_21030", range(21024, 21031), True),
)
KEY = ["seed", "split", "model", "features", "selector", "target"]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--log-dir", required=True)
    args, remaining = parser.parse_known_args()
    target = (ROOT / args.log_dir).resolve()
    assert target.parent.parent == ROOT / "runs"
    assert not target.exists()
    target.mkdir(parents=True)
    cells_out = target / "cells"
    cells_out.mkdir()
    base_fp = None
    provenance = []
    all_keys = set()
    for run_id, seeds, require_done in SOURCES:
        source = ROOT / "runs" / run_id
        assert source.is_dir()
        if require_done:
            assert (source / "DONE").is_file(), run_id
        config = json.loads((source / "config.json").read_text(encoding="utf-8"))
        fp_path = source / "checkpoints/fingerprint.json"
        fp = json.loads(fp_path.read_text(encoding="utf-8"))
        assert fp["phase"] == "structure"
        assert fp["source_sha256"] == digest(ORIGINAL)
        assert fp["feature_source_sha256"] == digest(ROOT / "scripts/reproduction/refresh_features_20261021.py")
        assert fp["data_sha256"] == digest(ROOT / config["arguments"]["data"])
        assert fp["features_sha256"] == digest(ROOT / config["arguments"]["features"])
        assert set(seeds).issubset(set(fp["seeds"]))
        if base_fp is None:
            base_fp = fp
            assert fp["seeds"] == list(range(21001, 21031))
            shutil.copy2(fp_path, target / "fingerprint.json")
        else:
            for field in ("data_sha256", "features_sha256", "source_sha256", "feature_source_sha256", "recipes", "phase"):
                assert fp[field] == base_fp[field], (run_id, field)
            assert fp["seeds"] == list(seeds)
        metrics_path = source / "metrics.csv"
        metrics = pd.read_csv(metrics_path)
        chosen = metrics[metrics.seed.isin(seeds)]
        assert len(chosen) == len(seeds) * len(base_fp["recipes"]), run_id
        assert not chosen.duplicated(KEY).any(), run_id
        for seed in seeds:
            assert len(chosen[chosen.seed == seed]) == len(base_fp["recipes"])
        cells_in = source / "checkpoints/cells"
        for row in chosen.itertuples(index=False):
            key = tuple(getattr(row, field) for field in KEY)
            assert key not in all_keys, key
            all_keys.add(key)
            record = cells_in / Path(row.prediction_file).with_suffix(".json")
            prediction = cells_in / row.prediction_file
            payload = json.loads(record.read_text(encoding="utf-8"))
            assert all(payload[field] == getattr(row, field) for field in KEY)
            assert digest(prediction) == payload["prediction_sha256"] == row.prediction_sha256
            assert not (cells_out / prediction.name).exists()
            shutil.copy2(prediction, cells_out / prediction.name)
            shutil.copy2(record, cells_out / record.name)
        provenance.append({
            "source_run_id": run_id,
            "seeds": list(seeds),
            "metric_rows_used": len(chosen),
            "source_metric_rows": len(metrics),
            "source_metrics_sha256": digest(metrics_path),
            "source_manifest_sha256": digest(source / "run_manifest.json"),
            "source_fingerprint_sha256": digest(fp_path),
            "source_done": require_done,
        })
    assert len(all_keys) == 3840
    (target / "PARALLEL_PROVENANCE.json").write_text(
        json.dumps({"sources": provenance, "cells_copied": len(all_keys),
                    "model_source_sha256": digest(ORIGINAL)}, indent=2), encoding="utf-8")
    sys.argv = [str(ORIGINAL), "--log-dir", args.log_dir, *remaining]
    runpy.run_path(str(ORIGINAL), run_name="__main__")


if __name__ == "__main__":
    main()
