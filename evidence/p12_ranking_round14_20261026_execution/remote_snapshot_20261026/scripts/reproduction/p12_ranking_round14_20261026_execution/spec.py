"""Static draft settings and call accounting; no model or data imports."""

STATUS = "DRAFT_FOR_REVIEW_NO_RUN"
WIDTHS = (48, 128, 64, 1)
PARAMETERS = sum(a*b+b for a, b in zip(WIDTHS[:-1], WIDTHS[1:]))
FORWARD_DENSE_MAC_PER_ROW = sum(a*b for a, b in zip(WIDTHS[:-1], WIDTHS[1:]))
BATCH_SIZE = 128
UPDATES = 1200
GRID = (
    {"id": "C0", "lr": 1e-3, "weight_decay": 1e-2},
    {"id": "C1", "lr": 3e-4, "weight_decay": 1e-2},
    {"id": "C2", "lr": 1e-3, "weight_decay": 1e-4},
    {"id": "C3", "lr": 3e-4, "weight_decay": 1e-4},
)


def call_budget(n_outer=60, n_independent_repeats=6, n_timing_seeds=3):
    per_outer_fits = 2*(3*len(GRID)+1)
    base_fits = n_outer*per_outer_fits
    repeat_fits = n_independent_repeats*per_outer_fits
    return {
        "status": STATUS,
        "outer_splits": n_outer,
        "formal_output_predictions": n_outer*7,
        "mlp_inner_fits": n_outer*2*3*len(GRID),
        "mlp_final_fits": n_outer*2,
        "mlp_independent_repeat_fits": repeat_fits,
        "mlp_total_fits": base_fits+repeat_fits,
        "mlp_predict_calls": base_fits+repeat_fits+n_timing_seeds*2*2,
        "mlp_optimizer_updates": (base_fits+repeat_fits)*UPDATES,
        "mlp_training_forward_calls": (base_fits+repeat_fits)*UPDATES,
        "mlp_training_row_exposures": (base_fits+repeat_fits)*UPDATES*BATCH_SIZE,
        "tabicl_contexts": n_outer+n_independent_repeats,
        "tabicl_predict_calls": n_outer+n_independent_repeats+n_timing_seeds*2,
        "tabicl_logical_views": (n_outer+n_independent_repeats+n_timing_seeds*2)*8,
        "tree_fits": n_outer*3,
        "tree_predict_calls": n_outer*3*2+n_timing_seeds*2*3,
        "tree_audit_mode": "saved-state replay of all three members on all outer splits",
        "timing_fits": 0,
    }
