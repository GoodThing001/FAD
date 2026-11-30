"""Draft connection to the unchanged round-10 TabICL adapter.

There is no executable experiment entrypoint. Runtime construction and model
calls belong to a separately authorized implementation/feasibility task.
"""
STATUS = "DRAFT_FOR_REVIEW_NO_RUN"
RUNTIME_MODULE = "scripts.reproduction.tabicl_round10_20261025.model"
EVALUATION_MODULE = "scripts.reproduction.rnafm_round9_20261025.common"
REUSE = {
    "runtime": RUNTIME_MODULE + ".Runtime",
    "eight_view_recording": RUNTIME_MODULE + ".Recorder",
    "training_state": RUNTIME_MODULE + ".fitted_state",
    "metrics": EVALUATION_MODULE + ".metrics",
    "shared_outer_split": EVALUATION_MODULE + ".outer_split",
    "fixed_tree_models": "scripts.reproduction.refresh_benchmark_20261021.make_model",
    "reference_sequence_blocks": "scripts.reproduction.refresh_features_20261021.sequence_blocks",
}


def estimator_from_existing_runtime(runtime, seed):
    """Use an already constructed fixed runtime; this helper performs no fit."""
    return runtime.estimator(int(seed))


def supplied_rows_for_saved_split(matrix, saved_split):
    """Slice one supplied feature matrix by explicitly supplied saved indices."""
    return matrix[saved_split["train"]], matrix[saved_split["test"]]
