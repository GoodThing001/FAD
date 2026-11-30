"""CPU geometry and allocation check for the RNA VNS/ILS study protocol."""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import random
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
TAG = "one_shot_1000_predict_gain_v2_20261031"
POSITIONS = [115, 116, 117, 118, 119, 133, 134, 135, 136, 137, 138, 139]
BASES = "ACGU"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def code(sequence):
    return "".join(sequence[p - 1] for p in POSITIONS)


def distance(a, b):
    return sum(x != y for x, y in zip(a, b))


def neighbors(parent, radius):
    for sites in itertools.combinations(range(12), radius):
        choices = [[b for b in BASES if b != parent[i]] for i in sites]
        for replacements in itertools.product(*choices):
            value = list(parent)
            for i, base in zip(sites, replacements):
                value[i] = base
            yield "".join(value)


def decode(value):
    result = []
    for _ in range(12):
        result.append(BASES[value % 4])
        value //= 4
    return "".join(reversed(result))


def choose_preanchors(rows):
    ordered = sorted(rows, key=lambda r: (float(r["gbsa"]), code(r["Sequence"]), r["candidate_id"]))
    available = ordered[:math.ceil(len(rows) / 4)]
    chosen = [available.pop(0)]
    nearest = {r["candidate_id"]: distance(code(r["Sequence"]), code(chosen[0]["Sequence"])) for r in available}
    while len(chosen) < 32:
        best = min(available, key=lambda r: (-nearest[r["candidate_id"]], float(r["gbsa"]), code(r["Sequence"]), r["candidate_id"]))
        available.remove(best)
        chosen.append(best)
        for row in available:
            key = row["candidate_id"]
            nearest[key] = min(nearest[key], distance(code(row["Sequence"]), code(best["Sequence"])))
    return chosen


def observed_status(parent, singles, doubles, tolerance=0.0):
    if len(singles) != 36 or any(v is None or not math.isfinite(v) for v in singles):
        return "UNRESOLVED_NEIGHBORHOOD"
    if min(singles) < parent - tolerance:
        return "NOT_SINGLE_STEP_OPTIMUM"
    if any(v is not None and math.isfinite(v) and v < parent - tolerance for v in doubles):
        return "OBSERVED_DOUBLE_ESCAPE"
    return "NO_OBSERVED_DOUBLE_ESCAPE"


def allocation(mechanism, arm_lists, known, heldout):
    mechanism_new = set(mechanism) - set(known) - set(heldout)
    search_union = set().union(*(set(x) for x in arm_lists)) - set(known) - set(heldout)
    search_only = search_union - mechanism_new
    coverage = 900 - len(mechanism_new) - len(search_only)
    return len(mechanism_new), len(search_only), coverage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, help="Fresh directory beneath reports/ or evidence/.")
    args = parser.parse_args()
    output = (ROOT / args.output).resolve()
    if not any(output.is_relative_to(ROOT / name) for name in ("reports", "evidence")):
        parser.error("output must be beneath this workspace's reports/ or evidence/")
    if output.exists():
        parser.error("output already exists; choose a fresh directory")
    wall = time.perf_counter()
    cpu = time.process_time()
    protected = [
        f"data/latest_20261021/pending_candidates_1000_predict_gain_v2_20261031.csv",
        f"reports/{TAG}/main/candidates_1000.csv",
        f"reports/{TAG}/main/R100_frozen.json",
        f"reports/{TAG}/main/manifest.json",
        f"reports/{TAG}/call_ledger.json",
        f"reports/{TAG}/confirmation_decision.json",
        f"configs/experiments/{TAG}/frozen_plan.json",
        f"runs/{TAG}/checkpoints/protocol_binding.json",
        f"runs/{TAG}/checkpoints/state.json",
        f"runs/{TAG}/checkpoints/PARKED",
        f"runs/{TAG}/PARKED",
        "data/latest_20261021/README.md",
    ]
    originals = {name: (ROOT / name).read_bytes() for name in protected}
    active = read_json(ROOT / "data/active_dataset.json")
    dataset_path = ROOT / active["path"]
    registry = [r for r in read_csv(ROOT / "data/registry.csv") if r["dataset_id"] == active["dataset_id"]]
    digest = hashlib.sha256(dataset_path.read_bytes()).hexdigest().upper()
    assert len(registry) == 1 and digest == active["sha256"].upper() == registry[0]["sha256"].upper()
    rows = read_csv(dataset_path)
    reference = read_json(ROOT / "data/latest_20261021/reference.json")
    assert reference["mutation_positions_1based"] == POSITIONS
    assert len(rows) == 2004 and len({r["Sequence"] for r in rows}) == 2004
    invariant = [i for i in range(149) if i + 1 not in POSITIONS]
    for row in rows:
        sequence = row["Sequence"]
        assert len(sequence) == 149 and set(sequence) <= set(BASES) and math.isfinite(float(row["gbsa"]))
        assert all(sequence[i] == reference["reference_sequence"][i] for i in invariant)
    v2_path = ROOT / f"reports/{TAG}/main/candidates_1000.csv"
    v2 = read_csv(v2_path)
    assert originals[protected[0]] == originals[protected[1]]
    r_rows = [r for r in v2 if r["R_external_holdout"] == "True"]
    r_record = read_json(ROOT / f"reports/{TAG}/main/R100_frozen.json")
    original_r = [r for r in read_csv(ROOT / "reports/one_shot_1000_design_v1_20261030/candidates_1000.csv") if r["R_external_holdout"] == "True"]
    v2_identity = [(r["candidate_id"], r["Sequence"]) for r in r_rows]
    v1_identity = [(r["candidate_id"], r["sequence"]) for r in original_r]
    assert len(v2) == 1000 and len(r_rows) == 100 and v2_identity == v1_identity
    assert [code(r["Sequence"]) for r in r_rows] == r_record["draw_order"]
    assert all(not r["gbsa"] and r["protocol_id"] == "PENDING_PROTOCOL" for r in v2)
    binding = read_json(ROOT / f"runs/{TAG}/checkpoints/protocol_binding.json")
    assert binding["protocol_id"] == "PENDING_PROTOCOL"
    d0 = {code(r["Sequence"]) for r in rows}
    reserved = {code(r["Sequence"]) for r in r_rows}
    assert not d0 & reserved
    parents = choose_preanchors(rows)
    a_values = {value[:5] for value in d0}
    b_values = {value[5:] for value in d0}
    pool = set(d0)
    pool.update(value for parent in d0 for value in neighbors(parent, 1))
    pool.update(value for row in parents for value in neighbors(code(row["Sequence"]), 2))
    pool.update(a + b for a in a_values for b in b_values)
    rng = random.Random(20261102)
    uniform = set()
    while len(uniform) < 32768:
        value = decode(rng.randrange(4 ** 12))
        if value not in d0 and value not in reserved:
            uniform.add(value)
    pool.update(uniform)
    pool.difference_update(reserved)
    upper_bound = 2004 + 2004 * 36 + 32 * 594 + len(a_values) * len(b_values) + 32768
    assert len(pool) <= upper_bound
    geometry = []
    for rank, row in enumerate(parents, 1):
        parent = code(row["Sequence"])
        n1 = set(neighbors(parent, 1))
        n2 = set(neighbors(parent, 2))
        assert len(n1) == 36 and len(n2) == 594 and not n1 & n2
        assert all(distance(parent, value) == 1 for value in n1)
        assert all(distance(parent, value) == 2 for value in n2)
        assert not (n1 | n2) - pool - reserved
        geometry.append({"pre_anchor_rank": rank, "candidate_id": row["candidate_id"],
                         "code": parent, "existing_gbsa": float(row["gbsa"]),
                         "known_single_neighbors": len(n1 & d0), "known_double_neighbors": len(n2 & d0),
                         "R_single_neighbors": len(n1 & reserved), "R_double_neighbors": len(n2 & reserved)})
    checks = {}
    checks["complete_neighborhood_escape"] = observed_status(0.0, [1.0] * 36, [-2.0]) == "OBSERVED_DOUBLE_ESCAPE"
    checks["incomplete_neighborhood_not_certified"] = observed_status(0.0, [1.0] * 35, [-2.0]) == "UNRESOLVED_NEIGHBORHOOD"
    checks["failed_neighbor_not_certified"] = observed_status(0.0, [1.0] * 35 + [None], [-2.0]) == "UNRESOLVED_NEIGHBORHOOD"
    checks["nonfinite_neighbor_not_certified"] = observed_status(0.0, [1.0] * 35 + [float("nan")], [-2.0]) == "UNRESOLVED_NEIGHBORHOOD"
    checks["improving_single_disproves_trap"] = observed_status(0.0, [-1.0] + [1.0] * 35, [-2.0]) == "NOT_SINGLE_STEP_OPTIMUM"
    checks["missing_double_not_filled_zero"] = observed_status(0.0, [1.0] * 36, [None]) == "NO_OBSERVED_DOUBLE_ESCAPE"
    checks["tolerance_boundary"] = observed_status(0.0, [-0.05] * 36, [-0.2], 0.1) == "OBSERVED_DOUBLE_ESCAPE"
    mechanism = set(range(400))
    separate = [list(range(400 + i * 80, 480 + i * 80)) for i in range(5)]
    checks["base_allocation"] = allocation(mechanism, separate, set(), set()) == (400, 400, 100)
    shared = [list(range(400, 480)) for _ in range(5)]
    checks["shared_recommendations_fill_coverage"] = allocation(mechanism, shared, set(), set()) == (400, 80, 420)
    checks["mechanism_overlap_fill_coverage"] = allocation(mechanism, [list(range(80))] * 5, set(), set()) == (400, 0, 500)
    checks["known_and_R_support_reused"] = allocation(mechanism, separate, {0}, {1}) == (398, 400, 102)
    checks["eight_anchors_five_arms_arithmetic"] = 8 * (36 + 7 + 7) == 400 and 5 * 8 * 10 == 400
    checks["reserved_R_disjoint_from_query_pool"] = not pool & reserved
    checks["registered_data_identity"] = digest == active["sha256"].upper()
    checks["v2_exact_bytes_preserved"] = all((ROOT / name).read_bytes() == value for name, value in originals.items())
    checks["no_model_modules_loaded"] = not any(name == "torch" or name == "tabicl" or name.startswith(("torch.", "tabicl.")) for name in sys.modules)
    assert all(checks.values()), checks
    output.mkdir(parents=True, exist_ok=False)
    snapshot = output / "v2_before"
    snapshot.mkdir()
    mapping = {}
    for index, (name, value) in enumerate(originals.items()):
        destination = snapshot / f"{index:02d}.bin"
        destination.write_bytes(value)
        mapping[name] = destination.name
    (snapshot / "files.json").write_text(json.dumps(mapping, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with (output / "pre_anchor_candidates.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        fields = list(geometry[0])
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(geometry)
    result = {
        "status": "PASS_CPU_PLANNING_CHECK_ONLY", "dataset_id": active["dataset_id"],
        "data_sha256": digest, "data_rows": len(rows), "mutable_positions": POSITIONS,
        "pre_anchor_candidates": 32, "final_anchors_selected": 0,
        "new_measurement_candidates_exported": 0, "R_count": 100,
        "observed_A_types": len(a_values), "observed_B_types": len(b_values),
        "shared_query_pool_rows": len(pool), "shared_candidate_pool_rows": len(pool - d0),
        "query_pool_upper_bound_rows": upper_bound,
        "future_canonical_blocks_actual_geometry": math.ceil(len(pool) / 256),
        "future_canonical_blocks_hard_limit": math.ceil(upper_bound / 256),
        "future_views_hard_limit": 8 * math.ceil(upper_bound / 256),
        "geometry_min_known_single_neighbors": min(r["known_single_neighbors"] for r in geometry),
        "geometry_max_known_single_neighbors": max(r["known_single_neighbors"] for r in geometry),
        "checks": checks, "protected_v2_files": len(originals),
        "model_calls_added": 0, "contexts_added": 0, "GPU_views_added": 0,
        "real_label_intakes": 0, "R_reveals": 0, "measurement_submissions": 0,
        "process_body_CPU_seconds": time.process_time() - cpu,
        "process_body_wall_seconds": time.perf_counter() - wall,
        "whole_task_CPU_seconds": None, "monetary_cost": None,
        "cost_scope": "CPU script body only; startup, document preparation and other reads are not fully metered",
        "real_batch_protocol": "PENDING_PROTOCOL", "real_batch_marker": "PARKED",
    }
    (output / "cpu_planning_check.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("status", "shared_query_pool_rows", "future_canonical_blocks_hard_limit", "protected_v2_files", "model_calls_added", "process_body_CPU_seconds")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
