"""Bind the predeclared fusion phase to the audited group-development decision."""
from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/experiments/feature_round3_20261024"
REPORT = ROOT / "reports/feature_round3_20261024"


def save_new(path: Path, value: dict) -> None:
    if path.exists():
        assert json.loads(path.read_text(encoding="utf-8")) == value
    else:
        path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def config(label: str, source: str, phase: str, start: int, count: int,
           promoted_group: str | None, smoke: bool = False) -> dict:
    arguments = {"plan": "configs/experiments/feature_round3_20261024/frozen_plan.json",
                 "data": "data/latest_20261021/dataset.csv",
                 "source-run": "runs/" + source,
                 "phase": phase, "seed-start": start, "seeds": count,
                 "workers": 1 if smoke else 6}
    if promoted_group:
        arguments["promoted-group"] = promoted_group
    if smoke:
        arguments["smoke"] = True
    return {"name": "feature_round3_fusion_" + label,
            "dataset_id": "fad_latest_20261021", "status": "smoke" if smoke else "development",
            "entrypoint": "scripts/reproduction/feature_round3_fusion_20261024.py",
            "supports_log_dir": True, "arguments": arguments,
            "acceptance": {"expect_marker": "DONE", "expect_exit_code": 0,
                           "expected_rows": count * (3 if promoted_group else 2)}}


def main() -> None:
    result = json.loads((REPORT / "group_development_summary.json").read_text(encoding="utf-8"))
    promoted = result["selected_group_recipe"]
    assert promoted in (None, "S01", "S02")
    for run in result["runs"].values():
        audit = json.loads((REPORT / f"{run}_audit.json").read_text(encoding="utf-8"))
        assert audit["status"] == "PASS" and audit["prediction_files"] == 210
    decision = {"selected_group_recipe": promoted,
                "decision_source": "reports/feature_round3_20261024/group_development_summary.json",
                "fusion_variants": ["F_EQ", "F_W3"] + (["F_REPLACE"] if promoted else []),
                "weight_grid_and_gate": "configs/experiments/feature_round3_20261024/frozen_plan.json"}
    save_new(CONFIG / "STAGE2_FROZEN.json", decision)
    for label, phase, start, count in (("smoke", "random", 41001, 1),
                                       ("development_random", "random", 41001, 30),
                                       ("development_motif", "motif", 43001, 30)):
        source = "feature_round3_group_development_" + ("motif" if phase == "motif" else "random") + "_20261024"
        save_new(CONFIG / f"fusion_{label}.json",
                 config(label, source, phase, start, count, promoted, smoke=(label == "smoke")))
    print(json.dumps(decision, ensure_ascii=False))


if __name__ == "__main__":
    main()
