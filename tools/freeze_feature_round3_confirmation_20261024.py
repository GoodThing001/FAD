"""Freeze conditional 100-seed runs after audited group and fusion development."""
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


def main() -> None:
    group = json.loads((REPORT / "group_development_summary.json").read_text(encoding="utf-8"))
    fusion = json.loads((REPORT / "fusion_development_summary.json").read_text(encoding="utf-8"))
    selected_group = group["selected_group_recipe"]
    selected_fusion = fusion["selected_fusion_recipe"]
    assert selected_group in (None, "S01", "S02")
    assert selected_fusion in (None, "F_W3", "F_REPLACE")
    assert selected_fusion != "F_REPLACE" or selected_group
    for run_id in list(group["runs"].values()) + list(fusion["runs"].values()):
        audit = json.loads((REPORT / f"{run_id}_audit.json").read_text(encoding="utf-8"))
        assert audit["status"] == "PASS"
    decision = {"selected_group_recipe": selected_group,
                "selected_fusion_recipe": selected_fusion,
                "confirmation_seeds": list(range(42001, 42101))
                if selected_group or selected_fusion else [],
                "decision_sources": [
                    "reports/feature_round3_20261024/group_development_summary.json",
                    "reports/feature_round3_20261024/fusion_development_summary.json"]}
    save_new(CONFIG / "STAGE3_FROZEN.json", decision)
    if not (selected_group or selected_fusion):
        print(json.dumps(decision, ensure_ascii=False))
        return
    group_ids = ["B01", "B02", "B03", "B04"] + (["S00", selected_group] if selected_group else [])
    save_new(CONFIG / "group_confirmation_ids.json", {"recipe_ids": group_ids})
    group_config = {"name": "feature_round3_group_confirmation",
                    "dataset_id": "fad_latest_20261021", "status": "confirmation",
                    "entrypoint": "scripts/reproduction/feature_round3_group_20261024.py",
                    "supports_log_dir": True,
                    "arguments": {
                        "plan": "configs/experiments/feature_round3_20261024/frozen_plan.json",
                        "data": "data/latest_20261021/dataset.csv",
                        "phase": "random", "seed-start": 42001, "seeds": 100,
                        "workers": 6,
                        "recipe-ids-file": "configs/experiments/feature_round3_20261024/group_confirmation_ids.json"},
                    "acceptance": {"expect_marker": "DONE", "expect_exit_code": 0,
                                   "expected_rows": len(group_ids) * 100}}
    save_new(CONFIG / "group_confirmation.json", group_config)
    fusion_ids = ["F_EQ"] + ([selected_fusion] if selected_fusion else [])
    save_new(CONFIG / "fusion_confirmation_ids.json", {"recipe_ids": fusion_ids})
    fusion_arguments = {"plan": "configs/experiments/feature_round3_20261024/frozen_plan.json",
                        "data": "data/latest_20261021/dataset.csv",
                        "source-run": "runs/feature_round3_group_confirmation_20261024",
                        "phase": "random", "seed-start": 42001, "seeds": 100,
                        "workers": 6,
                        "variants-file": "configs/experiments/feature_round3_20261024/fusion_confirmation_ids.json"}
    if selected_group:
        fusion_arguments["promoted-group"] = selected_group
    fusion_config = {"name": "feature_round3_fusion_confirmation",
                     "dataset_id": "fad_latest_20261021", "status": "confirmation",
                     "entrypoint": "scripts/reproduction/feature_round3_fusion_20261024.py",
                     "supports_log_dir": True, "arguments": fusion_arguments,
                     "acceptance": {"expect_marker": "DONE", "expect_exit_code": 0,
                                    "expected_rows": len(fusion_ids) * 100}}
    save_new(CONFIG / "fusion_confirmation.json", fusion_config)
    print(json.dumps(decision, ensure_ascii=False))


if __name__ == "__main__":
    main()
