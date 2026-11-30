"""Deploy the parallel structure configs and merge runner to the isolated server."""
from __future__ import annotations

import hashlib
import io
import json
import posixpath
from pathlib import Path

from sync_remote import connect, _mkdirs


ROOT = Path(__file__).resolve().parents[1]
REMOTE = "/home/hzeng/project/FAD_REFRESH_20261021"
CONFIGS = (
    "configs/experiments/refresh_parallel_20261023/structure_21017_21023.json",
    "configs/experiments/refresh_parallel_20261023/structure_21024_21030.json",
    "configs/experiments/refresh_parallel_20261023/fixed_baseline_recipes.json",
    "configs/experiments/refresh_parallel_20261023/fixed_baseline_confirmation.json",
    "configs/experiments/refresh_parallel_20261023/fixed_baseline_motif.json",
    "configs/experiments/refresh_parallel_20261023/structure_merge.json",
    "scripts/reproduction/refresh_structure_parallel_merge_20261023.py",
)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    client = connect()
    try:
        sftp = client.open_sftp()
        try:
            run = REMOTE + "/runs/refresh20261021_structure_recovery1"
            with sftp.open(run + "/checkpoints/fingerprint.json", "rb") as stream:
                fp = json.load(stream)
            assert fp["phase"] == "structure"
            assert fp["seeds"] == list(range(21001, 21031))
            assert len(fp["recipes"]) == 128
            assert fp["source_sha256"] == sha(ROOT / "scripts/reproduction/refresh_benchmark_20261021.py")
            assert fp["feature_source_sha256"] == sha(ROOT / "scripts/reproduction/refresh_features_20261021.py")
            with sftp.open(run + "/config.json", "rb") as stream:
                base = json.load(stream)["arguments"]
            for rel in CONFIGS:
                if rel.endswith(".py"):
                    config = None
                else:
                    config = json.loads((ROOT / rel).read_text(encoding="utf-8"))
                if config is None:
                    pass
                elif "arguments" in config:
                    args = config["arguments"]
                    assert (args["data"], args["features"]) == (base["data"], base["features"])
                    if args["phase"] == "structure":
                        assert args["workers"] == (1 if rel.endswith("structure_merge.json") else 3)
                        assert args["seeds"] * len(fp["recipes"]) == config["acceptance"]["expected_rows"]
                        seeds = set(range(args["seed-start"], args["seed-start"] + args["seeds"]))
                        assert seeds.issubset(set(fp["seeds"]))
                        if rel.endswith("structure_merge.json"):
                            assert config["entrypoint"] == "scripts/reproduction/refresh_structure_parallel_merge_20261023.py"
                            assert seeds == set(fp["seeds"])
                        else:
                            assert min(seeds) >= 21017
                    else:
                        assert args["phase"] in ("confirmation", "motif")
                        assert args["workers"] == 2
                        assert args["recipes"] == "configs/experiments/refresh_parallel_20261023/fixed_baseline_recipes.json"
                        assert config["acceptance"]["expected_rows"] == args["seeds"] * 2
                else:
                    assert config == {"recipes": [
                        {"model": "RF", "features": "P", "selector": "all", "target": "raw"},
                        {"model": "XGB", "features": "P", "selector": "all", "target": "raw"},
                    ]}
                remote = posixpath.join(REMOTE, rel)
                content = (ROOT / rel).read_bytes()
                try:
                    with sftp.open(remote, "rb") as stream:
                        assert stream.read() == content
                    print("already deployed", rel)
                    continue
                except FileNotFoundError:
                    pass
                _mkdirs(sftp, posixpath.dirname(remote))
                temporary = remote + ".uploading"
                with sftp.open(temporary, "wb") as stream:
                    stream.write(content)
                sftp.rename(temporary, remote)
                print("deployed", rel)
        finally:
            sftp.close()
    finally:
        client.close()


if __name__ == "__main__":
    main()
