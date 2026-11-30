"""Unexecuted train-only kernel; orchestration and runtime acceptance are pending."""
from __future__ import annotations

import numpy as np

from .objectives import ranknet_tensor, valid_pairs
from .spec import BATCH_SIZE, GRID, UPDATES


def fit_seed(outer_seed, inner_fold=None):
    """Use the same initialization, batch and dropout streams for M/R and grid cells."""
    return 10*int(outer_seed)+(0 if inner_fold is None else int(inner_fold)+1)


def fit_train_only(x_train, y_train, objective, grid_index, seed, device):
    """Fit exactly 1200 updates using only the supplied training portion."""
    import torch
    from sklearn.preprocessing import StandardScaler
    from .model import build_predictor

    x = np.asarray(x_train, dtype=np.float32)
    y = np.asarray(y_train, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 48 or y.shape != (len(x),):
        raise ValueError("training P12/label alignment")
    if len(x) < BATCH_SIZE or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("finite training data and a complete 128-row batch required")
    if objective not in ("M", "R") or not 0 <= grid_index < len(GRID):
        raise ValueError("fixed objective/grid")
    if np.all(y == y[0]):
        raise ValueError("constant training target: incomplete procedure")
    scaler = StandardScaler().fit(x)
    xt = torch.as_tensor(scaler.transform(x), dtype=torch.float32, device=device)
    target_mean = float(y.mean()) if objective == "M" else None
    target_std = float(y.std(ddof=0)) if objective == "M" else None
    yt = (torch.as_tensor((y-target_mean)/target_std, dtype=torch.float32, device=device)
          if objective == "M" else None)
    torch.manual_seed(int(seed))
    net = build_predictor().to(device=device, dtype=torch.float32)
    torch.manual_seed(int(seed)+20_000_000)
    generator = np.random.default_rng(int(seed)+10_000_000)
    cell = GRID[grid_index]
    optimizer = torch.optim.AdamW(net.parameters(), lr=cell["lr"],
                                 weight_decay=cell["weight_decay"],
                                 betas=(0.9, 0.999), eps=1e-8)
    schedule = np.empty((UPDATES, BATCH_SIZE), dtype=np.int32)
    seen = np.zeros(len(y)*(len(y)-1)//2, dtype=bool) if objective == "R" else None
    records = []
    valid_pair_exposures = 0
    zero_pair_steps = 0
    clipped_steps = 0
    net.train()
    for step in range(UPDATES):
        rows = generator.choice(len(y), BATCH_SIZE, replace=False)
        schedule[step] = rows
        optimizer.zero_grad(set_to_none=True)
        scores = net(xt[rows]).reshape(-1)
        if objective == "M":
            loss = torch.mean((scores-yt[rows])**2)
            pair_count = None
        else:
            loss, pair_count = ranknet_tensor(scores, y[rows])
            valid_pair_exposures += pair_count
            zero_pair_steps += int(pair_count == 0)
            left, right, _ = valid_pairs(y[rows])
            a = np.minimum(rows[left], rows[right])
            b = np.maximum(rows[left], rows[right])
            seen[a*len(y)-a*(a+1)//2+b-a-1] = True
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("nonfinite training loss")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0,
                                             error_if_nonfinite=True)
        clipped_steps += int(float(norm) > 5.0)
        optimizer.step()
        if step == 0 or (step+1) % 100 == 0:
            records.append({"update": step+1, "loss": float(loss.detach()),
                            "gradient_norm_before_clip": float(norm),
                            "valid_pairs_this_batch": pair_count})
    net.eval()
    state = {name: tensor.detach().cpu().clone() for name, tensor in net.state_dict().items()}
    if not all(bool(torch.isfinite(value).all()) for value in state.values()):
        raise FloatingPointError("nonfinite final parameters")
    return {
        "objective": objective, "grid_index": grid_index, "fit_seed": int(seed),
        "state_dict": state, "x_mean": scaler.mean_, "x_scale": scaler.scale_,
        "target_mean": target_mean, "target_std": target_std,
        "batch_schedule_local_training_rows": schedule,
        "updates": UPDATES, "training_forward_calls": UPDATES,
        "training_row_exposures": UPDATES*BATCH_SIZE,
        "valid_pair_exposures": valid_pair_exposures if objective == "R" else None,
        "distinct_valid_pairs": int(seen.sum()) if seen is not None else None,
        "zero_pair_steps": zero_pair_steps if objective == "R" else None,
        "clipped_steps": clipped_steps, "training_trace": records,
    }


def predict_from_state(state, x_query, device):
    """Query labels are not accepted; M returns original-scale energy predictions."""
    import torch
    from .model import build_predictor

    x = np.asarray(x_query, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != 48 or not np.isfinite(x).all():
        raise ValueError("finite P12 query rows required")
    net = build_predictor().to(device=device, dtype=torch.float32)
    net.load_state_dict(state["state_dict"], strict=True)
    net.eval()
    with torch.inference_mode():
        values = net(torch.as_tensor((x-state["x_mean"])/state["x_scale"],
                                    dtype=torch.float32, device=device)).reshape(-1).cpu().numpy()
    if state["objective"] == "M":
        values = values*state["target_std"]+state["target_mean"]
    if not np.isfinite(values).all():
        raise FloatingPointError("nonfinite prediction")
    return values


def select_inner(records):
    """Require all four settings and all three folds; rank by mean inner Spearman."""
    cells = []
    for grid_index in range(len(GRID)):
        rows = [r for r in records if r["grid_index"] == grid_index]
        if (len(rows) != 3 or {r["fold"] for r in rows} != {0, 1, 2}
                or any(r["status"] != "COMPLETE" or not np.isfinite(r["spearman"])
                       for r in rows)):
            raise ValueError("incomplete inner procedure: no selection/promotion")
        cells.append(float(np.mean([r["spearman"] for r in rows])))
    if len(records) != 3*len(GRID):
        raise ValueError("unexpected inner record count")
    best = max(cells)
    return next(i for i, value in enumerate(cells) if best-value <= 1e-12), cells
