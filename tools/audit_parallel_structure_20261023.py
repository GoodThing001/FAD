"""Audit the merged structure run and its disjoint source predictions."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from audit_refresh_predictions_20261021 import audit, sha


ROOT = Path(__file__).resolve().parents[1]
RUN_ID = "refresh20261023_structure_parallel_merged"
SOURCES = (
    ("refresh20261021_structure_recovery1", range(21001, 21017)),
    ("refresh20261023_structure_shard_21017_21023", range(21017, 21024)),
    ("refresh20261023_structure_shard_21024_21030", range(21024, 21031)),
)


def main() -> None:
    result = audit(RUN_ID)
    merged = ROOT / "evidence/refresh_20261021/runs" / RUN_ID
    provenance = json.loads((merged / "checkpoints/PARALLEL_PROVENANCE.json").read_text(encoding="utf-8"))
    assert provenance["cells_copied"] == 3840
    assert len(provenance["sources"]) == len(SOURCES)
    copied = 0
    for source_record, (run_id, seeds) in zip(provenance["sources"], SOURCES):
        source = ROOT / "evidence/refresh_20261021/runs" / run_id
        assert source_record["source_run_id"] == run_id
        assert source_record["seeds"] == list(seeds)
        assert sha(source / "metrics.csv") == source_record["source_metrics_sha256"]
        assert sha(source / "run_manifest.json") == source_record["source_manifest_sha256"]
        assert sha(source / "checkpoints/fingerprint.json") == source_record["source_fingerprint_sha256"]
        if run_id != "refresh20261021_structure_recovery1":
            assert (source / "DONE").is_file()
        metrics = pd.read_csv(source / "metrics.csv")
        chosen = metrics[metrics.seed.isin(seeds)]
        assert len(metrics) == source_record["source_metric_rows"]
        assert len(chosen) == source_record["metric_rows_used"] == len(seeds) * 128
        for row in chosen.itertuples(index=False):
            name = row.prediction_file
            for suffix in (".csv", ".json"):
                filename = Path(name).with_suffix(suffix).name
                assert sha(source / "checkpoints/cells" / filename) == sha(merged / "checkpoints/cells" / filename)
            copied += 1
    assert copied == 3840
    first_run = ROOT / "evidence/refresh_20261021/runs/refresh20261021_structure"
    recovered = 0
    for original in (first_run / "checkpoints/cells").glob("*.json"):
        for suffix in (".json", ".csv"):
            filename = original.with_suffix(suffix).name
            assert sha(first_run / "checkpoints/cells" / filename) == sha(merged / "checkpoints/cells" / filename)
        recovered += 1
    assert recovered == 640
    result["recovered_cells_reverified"] = recovered
    result["parallel_source_cells_reverified"] = copied
    result["parallel_source_runs"] = [run_id for run_id, _ in SOURCES]
    output = ROOT / "reports/dataset_refresh_20261021" / f"{RUN_ID}_prediction_audit.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
