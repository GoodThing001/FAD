"""Create the unchanged 100-seed confirmation config only after audited promotion."""
from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/spearman_round8_20261024/development_analysis.json"
CONFIG = ROOT / "configs/experiments/spearman_round8_20261024/confirmation_random.json"


def main() -> None:
    development = json.loads(REPORT.read_text(encoding="utf-8"))
    family = development["promoted_family"]
    if family is None:
        raise ValueError("no family passed development gates")
    if not development["decisions"][family]["pass"]:
        raise ValueError("promoted family did not pass")
    config = {
        "name": "spearman_round8_confirmation_random",
        "dataset_id": "fad_latest_20261021",
        "status": "confirmation",
        "entrypoint": "scripts/reproduction/spearman_round8_experiment_20261025_v2.py",
        "supports_log_dir": True,
        "arguments": {
            "plan": "configs/experiments/spearman_round8_20261024/frozen_plan.json",
            "data": "data/latest_20261021/dataset.csv", "phase": "random",
            "seed-start": 92001, "seeds": 100, "workers": 6, "families": family},
        "acceptance": {"expect_marker": "DONE", "expect_exit_code": 0, "expected_rows": 500},
    }
    if CONFIG.exists():
        if json.loads(CONFIG.read_text(encoding="utf-8")) != config:
            raise ValueError("existing confirmation config differs")
    else:
        CONFIG.write_text(json.dumps(config, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(CONFIG)


if __name__ == "__main__":
    main()
