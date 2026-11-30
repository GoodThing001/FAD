"""Write development-only launch configurations without changing frozen originals."""
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
directory=ROOT/"configs/experiments/tabicl_round10_20261025_execution"
directory.mkdir(exist_ok=True)
for phase,start in (("random",111001),("motif",113001)):
    config={"dataset_id":"fad_latest_20261021","supports_log_dir":True,
        "name":"tabicl_round10_20261025_development_"+phase,
        "entrypoint":"scripts/reproduction/tabicl_round10_20261025/benchmark.py",
        "arguments":{"plan":"configs/experiments/tabicl_round10_20261025/frozen_plan.json",
            "data":"data/latest_20261021/dataset.csv","phase":phase,"seed-start":start,"seeds":30,"workers":6},
        "acceptance":{"expect_marker":"DONE","expect_exit_code":0,"expected_rows":150}}
    (directory/("development_"+phase+".json")).write_text(json.dumps(config,indent=2)+"\n",encoding="utf-8")
config={"dataset_id":"fad_latest_20261021","supports_log_dir":True,"name":"tabicl_round10_20261025_audit_replay",
    "entrypoint":"scripts/reproduction/tabicl_round10_20261025/replay.py",
    "arguments":{"data":"data/latest_20261021/dataset.csv"},
    "acceptance":{"expect_marker":"DONE","expect_exit_code":0,"expected_rows":6}}
(directory/"audit_replay.json").write_text(json.dumps(config,indent=2)+"\n",encoding="utf-8")
(directory/"execution_authorization.json").write_text(json.dumps({"authorization":"User requested implementation and formal development only",
    "frozen_original":"configs/experiments/tabicl_round10_20261025/frozen_plan.json",
    "development_splits":60,"outputs":300,"confirmation_authorized":False,
    "confirmation_qualification":"All frozen development gates and random mean Spearman >=0.60; report eligibility only",
    "scheduled_monitoring":False,"parameter_or_budget_changes":False},indent=2)+"\n",encoding="utf-8")
print(directory)
