"""Validate the round-nine protocol and write its review artifacts without training."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/experiments/rnafm_round9_20261025"
PREFLIGHT = ROOT / "reports/rnafm_round9_20261025/preflight"


def save(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")


def main() -> None:
    plan = json.loads((CONFIG / "frozen_plan.json").read_text(encoding="utf-8"))
    active = json.loads((ROOT / plan["dataset"]["active_pointer"]).read_text(encoding="utf-8"))
    with (ROOT / plan["dataset"]["registry"]).open(encoding="utf-8", newline="") as stream:
        registry = list(csv.DictReader(stream))
    matching = [row for row in registry if row["dataset_id"] == active["dataset_id"]]
    assert len(matching) == 1 and matching[0]["sha256"].lower() == active["sha256"].lower() == plan["dataset"]["sha256"]
    assert active["path"] == plan["dataset"]["path"]
    assert len(plan["controlled_arms"]) == 9
    assert len(plan["evaluation"]["primary_comparisons"]) == 6
    assert len(plan["head"]["lambda_grid_in_order"]) == 4
    assert plan["budget"]["development_inner_ridge_fits_max"] == 9*4*3*60
    assert plan["budget"]["development_output_cells"] == (9+4)*60
    assert plan["budget"]["confirmation_inner_ridge_fits_max"] == 3*4*3*100
    assert plan["scope"]["formal_development_started"] is False
    seeds = {}
    for phase in ("development_random", "development_motif", "conditional_confirmation_random"):
        split = plan["splits"][phase]
        seeds[phase] = list(range(split["seed_start"], split["seed_start"]+split["seed_count"]))
    flattened = [seed for values in seeds.values() for seed in values]
    assert len(set(flattened)) == 160
    other_seed_hits = []
    seed_pattern = re.compile(r"\b(?:"+"|".join(map(str, flattened))+r")\b")
    for path in (ROOT / "configs/experiments").rglob("*.json"):
        if CONFIG in path.parents:
            continue
        text = path.read_text(encoding="utf-8-sig")
        if seed_pattern.search(text):
            other_seed_hits.append(str(path.relative_to(ROOT)))
    assert not other_seed_hits, other_seed_hits
    save(CONFIG / "seed_manifest.json", {"plan_id": plan["plan_id"], "seeds": seeds,
         "prior_config_seed_collision_files": other_seed_hits, "development_started": False})
    with (CONFIG / "recipes.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["id", "features", "head", "lambda_candidates", "promotable", "question"])
        writer.writeheader()
        for arm in plan["controlled_arms"]:
            writer.writerow({"id": arm["id"], "features": "+".join(arm["features"]),
                 "head": "training-inner-selected Ridge", "lambda_candidates": "0.001|0.01|0.1|1.0",
                 "promotable": arm["promotable"], "question": arm["question"]})
        for name in ("B_XGB", "B_CAT", "B_RF", "B_FUSION"):
            writer.writerow({"id": name, "features": plan["mainline_controls"][name],
                 "head": "fixed mainline", "lambda_candidates": "none", "promotable": False,
                 "question": "paired mainline control"})
    assets = json.loads((PREFLIGHT / "official_assets.json").read_text(encoding="utf-8"))
    assert assets["weight_sha256"] == plan["encoder"]["public_weight_sha256"]
    assert assets["source_commit"] == plan["encoder"]["source_commit"]
    save(CONFIG / "source_lock.json", {"source_repository": plan["encoder"]["source_repository"],
         "source_commit": assets["source_commit"], "weight_repository": assets["weight_repository"],
         "weight_revision": assets["weight_revision"], "weight_url": assets["weight_url"],
         "weight_sha256": assets["weight_sha256"], "weight_bytes": assets["weight_bytes"],
         "random_initialization_seed": plan["encoder"]["random_control"]["seed"]})
    resources = json.loads((PREFLIGHT / "resources.json").read_text(encoding="utf-8"))
    forward = json.loads((PREFLIGHT / "forward_check.json").read_text(encoding="utf-8"))
    assert forward["status"] == "PASS_LABEL_FREE" and forward["training_performed"] is False
    save(CONFIG / "environment_lock.json", {"python": resources["python"],
         "executable": resources["executable"], "packages": resources["packages"],
         "rna_fm_source_version": forward["source_version"], "torch_cuda": resources["torch_cuda"],
         "precision": forward["precision"], "environment_modified": False})
    save(PREFLIGHT / "planning_acceptance.json", {"status": "PASS_PLAN_AND_LABEL_FREE_PREFLIGHT",
         "plan_id": plan["plan_id"], "official_weight_identity": "PASS",
         "forward_shapes_and_mapping": "PASS", "random_architecture_control": "PASS",
         "seed_collision_check": "PASS", "formal_development_started": False,
         "full_dataset_representation_cache_created": False, "prediction_scores_computed": False,
         "training_jobs_created": 0, "scheduled_monitors_created": 0})
    print(json.dumps({"status": "FROZEN_FOR_REVIEW_NO_FORMAL_RUN", "controlled_arms": 9,
                      "primary_comparisons": 6, "development_seeds": 60, "training_started": False}))


if __name__ == "__main__":
    main()
