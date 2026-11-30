"""Continue frozen main-line confirmation from the audited parallel structure run."""
from __future__ import annotations

import json

import refresh_main_continue_recovery1_20261024 as continuation


continuation.RECOVERY = "refresh20261023_structure_parallel_merged"
continuation.APPROVAL = continuation.ROOT / "reports/main_recovery_approval_20261022.json"
original_write = continuation.write_or_match


def write_with_precomputed_baselines(path, obj):
    if path.name in ("confirmation.json", "motif.json") and path.parent.name == "refresh_20261021":
        phase = path.stem
        obj = json.loads(json.dumps(obj))
        obj["entrypoint"] = "scripts/reproduction/refresh_benchmark_precomputed_20261023.py"
        obj["arguments"]["precompute-source"] = (
            f"runs/refresh20261023_fixed_baseline_{phase}")
    original_write(path, obj)


continuation.write_or_match = write_with_precomputed_baselines


original_validate = continuation.validate_inputs


def validate_with_precomputed_baselines():
    result = original_validate()
    for phase in ("confirmation", "motif"):
        source = continuation.ROOT / "runs" / f"refresh20261023_fixed_baseline_{phase}"
        assert (source / "DONE").is_file(), source
    return result


continuation.validate_inputs = validate_with_precomputed_baselines


if __name__ == "__main__":
    continuation.main()
