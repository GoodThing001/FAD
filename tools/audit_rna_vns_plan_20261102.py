"""Review saved protocol arithmetic, source geometry and preserved v2 bytes on CPU."""
import csv
import json
import math
from pathlib import Path
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "reports/rna_vns_ils_plan_20261102"


def main():
    started = time.process_time()
    wall = time.perf_counter()
    plan = json.loads((OUTPUT / "study_plan.json").read_text(encoding="utf-8"))
    preflight = json.loads((OUTPUT / "cpu_preflight/cpu_planning_check.json").read_text(encoding="utf-8"))
    before = OUTPUT / "cpu_preflight/v2_before"
    copies = json.loads((before / "files.json").read_text(encoding="utf-8"))
    assert len(copies) == 12
    for relative, name in copies.items():
        assert (ROOT / relative).read_bytes() == (before / name).read_bytes(), relative
    with (ROOT / "data/latest_20261021/dataset.csv").open(encoding="utf-8-sig", newline="") as handle:
        dataset = {row["candidate_id"]: row for row in csv.DictReader(handle)}
    with (OUTPUT / "cpu_preflight/pre_anchor_candidates.csv").open(encoding="utf-8-sig", newline="") as handle:
        parents = list(csv.DictReader(handle))
    positions = plan["mutable_positions_1based"]
    observed_codes = ["".join(row["Sequence"][p - 1] for p in positions) for row in dataset.values()]
    assert len(dataset) == 2004 and len(parents) == 32
    for parent in parents:
        source = dataset[parent["candidate_id"]]
        value = "".join(source["Sequence"][p - 1] for p in positions)
        assert parent["code"] == value and float(parent["existing_gbsa"]) == float(source["gbsa"])
        histogram = {1: 0, 2: 0}
        for other in observed_codes:
            d = len([1 for first, second in zip(value, other) if first != second])
            if d in histogram:
                histogram[d] += 1
        assert int(parent["known_single_neighbors"]) == histogram[1]
        assert int(parent["known_double_neighbors"]) == histogram[2]
    a = plan["allocation"]
    anchors = plan["anchors"]
    assert anchors["count"] == 8
    assert anchors["count"] * (anchors["single_relations_per_anchor"] + anchors["directed_double_relations_per_anchor"] + anchors["random_double_relations_per_anchor"]) == a["mechanism_maximum_new"] == 400
    assert len(plan["arms"]) == 5
    assert a["recommendations_per_arm_block"] * plan["search"]["blocks_per_seed"] == a["recommendation_slots_per_arm"] == 80
    assert len(plan["arms"]) * a["recommendation_slots_per_arm"] == a["five_arm_maximum_new"] == 400
    assert a["original_R100"] + a["mechanism_maximum_new"] + a["five_arm_maximum_new"] + a["coverage_minimum_new"] == 1000
    for m, s in [(400, 400), (398, 400), (400, 0), (100, 80), (0, 0)]:
        coverage = 900 - m - s
        assert coverage >= 100 and 100 + m + s + coverage == 1000
    assert math.comb(12, 2) * 3**2 == 594 and 12 * 3 == 36
    budget = plan["future_budget_proposal_NOT_AUTHORIZATION"]
    assert plan["query_pool"]["actual_query_rows_CPU"] == preflight["shared_query_pool_rows"]
    assert budget["prediction_attempts_maximum"] == math.ceil(preflight["shared_query_pool_rows"] / 256) == 599
    assert budget["charged_views_maximum"] == 8 * budget["prediction_attempts_maximum"] == 4792
    for phase in ("development_seeds", "confirmation_seeds"):
        seeds = plan["search"][phase]
        assert seeds["last"] - seeds["first"] + 1 == seeds["count"]
    assert plan["search"]["development_seeds"]["last"] < plan["search"]["confirmation_seeds"]["first"]
    assert plan["search"]["confirmation_seeds"]["last"] < plan["search"]["prospective_seed"]
    assert sum(bool(value) for value in plan["current_authorization"].values()) == 1
    assert not any(key == "torch" or key == "tabicl" or key.startswith(("torch.", "tabicl.")) for key in sys.modules)
    text = (ROOT / "docs/项目记录/05_选样与标签量/VNS_ILS与局部最优验证/同预算比较与1000条选样方案_20261102.md").read_text(encoding="utf-8")
    for required in ("153137", "151133", "4792", "599", "UNRESOLVED_NEIGHBORHOOD", "POOL_BOUNDARY", "INCOMPLETE_NOMINATIONS", "PENDING_PROTOCOL/PARKED"):
        assert required in text, required
    result = {
        "status": "PASS_INDEPENDENT_SAVED_PLAN_REVIEW",
        "imports_production_planning_validators": False,
        "v2_files_exact_bytes_unchanged": len(copies),
        "preanchor_geometry_recomputed_from_D0": len(parents),
        "allocation": "100_R + up_to_400_M + up_to_400_S + at_least_100_C",
        "model_calls_added": 0,
        "new_measurement_candidates_exported": 0,
        "real_label_reads": "existing_D0_only; no_sealed_R_access",
        "measurement_submissions": 0,
        "process_body_CPU_seconds": time.process_time() - started,
        "process_body_wall_seconds": time.perf_counter() - wall,
    }
    target = OUTPUT / "independent_plan_review.json"
    with target.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
