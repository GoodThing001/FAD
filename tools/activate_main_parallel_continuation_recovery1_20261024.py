"""Activate main-line confirmation after the parallel structure audit passes."""
from __future__ import annotations

import posixpath
import json

import activate_main_continuation_20261022 as activation
from sync_remote import connect


def main() -> None:
    structure = "refresh20261023_structure_parallel_merged"
    audit_path = (activation.ROOT / "reports/dataset_refresh_20261021"
                  / f"{structure}_prediction_audit.json")
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    assert audit["status"] == "PASS" and audit["parallel_source_cells_reverified"] == 3840
    dependencies = (
        "tools/refresh_main_continue_recovery1_20261024.py",
        "scripts/reproduction/refresh_benchmark_precomputed_20261023.py",
    )
    client = connect()
    try:
        sftp = client.open_sftp()
        try:
            for dependency in dependencies:
                remote = posixpath.join(activation.REMOTE, dependency)
                content = (activation.ROOT / dependency).read_bytes()
                try:
                    with sftp.open(remote, "rb") as stream:
                        assert stream.read() == content
                except FileNotFoundError:
                    sftp.put(str(activation.ROOT / dependency), remote)
        finally:
            sftp.close()
    finally:
        client.close()
    activation.STRUCTURE = structure
    activation.SOURCE = "tools/refresh_main_parallel_continue_recovery1_20261024.py"
    activation.LAUNCHER_LOG = "main_continuation_launcher2.log"
    activation.main()


if __name__ == "__main__":
    main()
