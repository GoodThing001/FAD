"""Stop the recovery runner after seed 21016 to avoid overlapping seed shards."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import time

from sync_remote import connect
from refresh_remote_20261021 import REMOTE


RUN = "refresh20261021_structure_recovery1"
CHILD_PID = 4048626


def main() -> None:
    client = connect()
    try:
        sftp = client.open_sftp()
        try:
            run = REMOTE + "/runs/" + RUN
            with sftp.open(run + "/metrics.csv", "rb") as stream:
                metrics_bytes = stream.read()
            rows = list(csv.DictReader(io.StringIO(metrics_bytes.decode("utf-8"))))
            counts = {seed: 0 for seed in range(21001, 21017)}
            for row in rows:
                seed = int(row["seed"])
                if seed in counts:
                    counts[seed] += 1
            assert len(rows) >= 2048 and all(count == 128 for count in counts.values())
            try:
                sftp.stat(run + "/DONE")
                raise RuntimeError("Recovery already completed")
            except FileNotFoundError:
                pass
            marker = REMOTE + "/reports/structure_parallel_cutoff_20261023.json"
            try:
                sftp.stat(marker)
                raise RuntimeError("Cutoff already recorded")
            except FileNotFoundError:
                pass
            stdin, stdout, stderr = client.exec_command(
                f"ps -o args= -p {CHILD_PID}", timeout=10)
            command = stdout.read().decode("utf-8", "replace")
            assert stdout.channel.recv_exit_status() == 0
            assert "refresh_structure_recovery_20261021.py" in command
            assert "--workers 2" in command and "--seed-start 21001" in command
            stdin, stdout, stderr = client.exec_command(
                f"kill -INT {CHILD_PID}", timeout=10)
            assert stdout.channel.recv_exit_status() == 0
            for _ in range(30):
                time.sleep(1)
                stdin, stdout, stderr = client.exec_command(
                    f"ps -p {CHILD_PID} -o pid=", timeout=10)
                if not stdout.read().strip():
                    break
            else:
                raise RuntimeError("SIGINT sent but recovery child has not exited")
            payload = {
                "run_id": RUN,
                "decision": "stop_after_seed_21016_for_disjoint_parallel_shards",
                "first_16_seeds_complete": True,
                "metric_rows_when_stopped": len(rows),
                "metrics_sha256_at_request": hashlib.sha256(metrics_bytes).hexdigest(),
                "child_pid": CHILD_PID,
            }
            with sftp.open(marker, "wb") as stream:
                stream.write(json.dumps(payload, indent=2).encode("utf-8"))
            print(json.dumps(payload))
        finally:
            sftp.close()
    finally:
        client.close()


if __name__ == "__main__":
    main()
