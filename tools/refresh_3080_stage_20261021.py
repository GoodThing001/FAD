"""Windows-side launcher for isolated, unchanged FAD refresh stages."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUNS = {"selection": "refresh20261021_selection", "dock": "refresh20261021_dock"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def verify() -> dict:
    manifest = json.loads((ROOT / "deployed_input_manifest.json").read_text(encoding="utf-8"))
    for relative, expected in manifest["files"].items():
        path = ROOT / relative
        if not path.is_file() or sha256(path) != expected:
            raise ValueError(f"Input mismatch: {relative}")
    return {"verified_files": len(manifest["files"]), "nupack_sha256": manifest["files"]["data/features/refresh_20261021/nupack.csv"]}


def launch(stage: str) -> dict:
    verify()
    run_id = RUNS[stage]
    folder = ROOT / "runs" / run_id
    if folder.exists():
        raise FileExistsError(f"Run already exists: {folder}")
    folder.parent.mkdir(exist_ok=True)
    config = f"configs/experiments/refresh_20261021/{stage}.json"
    command = [sys.executable, "scripts/run_experiment.py", config, "--run-id", run_id]
    log = ROOT / "runs" / f"{run_id}_launcher.log"
    with log.open("x", encoding="utf-8") as out:
        creationflags = subprocess.CREATE_NO_WINDOW | subprocess.DETACHED_PROCESS
        process = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL,
                                   stdout=out, stderr=subprocess.STDOUT,
                                   creationflags=creationflags, close_fds=True,
                                   env={**os.environ, "PYTHONUTF8": "1",
                                        "PYTHONIOENCODING": "utf-8",
                                        "OMP_NUM_THREADS": "1",
                                        "OPENBLAS_NUM_THREADS": "1",
                                        "MKL_NUM_THREADS": "1"})
    return {"run_id": run_id, "pid": process.pid, "config": config}


def status() -> list[dict]:
    out = []
    for stage, run_id in RUNS.items():
        folder = ROOT / "runs" / run_id
        metrics = folder / "metrics.csv"
        rows = None
        if metrics.is_file():
            with metrics.open(encoding="utf-8-sig", newline="") as stream:
                rows = sum(1 for _ in csv.DictReader(stream))
        cells = folder / "checkpoints" / "cells"
        out.append({"stage": stage, "run_id": run_id,
                    "marker": next((name for name in ("DONE", "FAILED", "PARKED")
                                    if (folder / name).exists()),
                                   "RUNNING" if folder.exists() else "NOT_STARTED"),
                    "metric_rows": rows,
                    "checkpoint_jsons": sum(1 for _ in cells.glob("*.json")) if cells.is_dir() else 0})
    return out


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in ("verify", "launch", "status"):
        raise SystemExit("usage: stage.py verify | launch selection|dock | status")
    mode = sys.argv[1]
    if mode == "verify":
        result = verify()
    elif mode == "launch":
        result = launch(sys.argv[2])
    else:
        result = status()
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
