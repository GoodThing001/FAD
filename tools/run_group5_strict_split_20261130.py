"""Tune prediction blends separately on each validation partition."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import rankdata
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from run_group5_final_20261129 import ROOT, load_inputs, metrics, write

TAG = "group5_strict_split_20261130"
OUT = ROOT / "reports" / TAG
BASE = ROOT / "reports/group5_final_20261129"


def categorical_features(codes):
    columns = [4 * i + codes[:, i].astype(int) for i in range(12)]
    offset = 48
    for i in range(12):
        for j in range(i + 1, 12):
            columns.append(offset + 4 * codes[:, i].astype(int) + codes[:, j])
            offset += 16
    column = np.column_stack(columns).ravel()
    row = np.repeat(np.arange(len(codes)), len(columns))
    return sparse.csr_matrix((np.ones(len(row)), (row, column)), shape=(len(codes), offset))


def spearman(y, predictions):
    ranks = rankdata(predictions, axis=1)
    ranks -= ranks.mean(axis=1, keepdims=True)
    truth = rankdata(y)
    truth -= truth.mean()
    return (ranks @ truth) / (np.linalg.norm(ranks, axis=1) * np.linalg.norm(truth))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-splits", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    from scripts.reproduction.spearman055_20261110.pfn_group36 import _load_backend, estimator_parameters
    from scripts.reproduction.spearman055_20261110.pfn_subopt_stem2 import mixed_frame

    plan = json.loads((ROOT / "configs/experiments" / TAG / "execute.json").read_text())["protocol"]
    table, codes, extra = load_inputs()
    y, ids, source = table.gbsa.to_numpy(), table.candidate_id.to_numpy(str), table.source.to_numpy(str)
    features = categorical_features(codes)
    old_splits = [s for s in json.loads(args.baseline_splits.read_text()) if s["task"] == "all_sources"]
    assert [s["seed"] for s in old_splits] == list(range(112901001, 112901101))
    splits = []
    for old in old_splits:
        seed, pool, test = old["seed"], np.array(old["train"]), np.array(old["test"])
        train, valid = train_test_split(pool, test_size=862, random_state=seed + 106001, stratify=source[pool])
        assert (len(train), len(valid), len(test)) == (4020, 862, 862)
        assert len(np.unique(np.r_[train, valid, test])) == len(table)
        splits.append(dict(seed=seed, train=np.sort(train).tolist(), validation=valid.tolist(), test=test.tolist()))
    OUT.mkdir(parents=True, exist_ok=True)
    cells_dir = OUT / "cells"
    cells_dir.mkdir(exist_ok=False)
    write(OUT / "splits.json", splits)

    assets = json.loads((ROOT / "configs/experiments/spearman055_20261110/assets.json").read_text())
    spec, identity = assets["TabPFN"], Path(assets["identity_root"])
    backend, info = _load_backend(dict(source_path=str(identity / spec["source_path"]),
                                       weight_path=str(identity / spec["weight_path"])))
    torch = backend.torch
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    write(OUT / "environment.json", dict(identity=info, GPU=torch.cuda.get_device_name(), workers=1))
    params = estimator_parameters(backend)
    alphas = plan["ridge_alpha"]
    grid = [(w, 0, None) for w in plan["pfn_median_weights"]]
    grid += [(w, a, alpha) for a in plan["ridge_weights"][:-1]
             for w in plan["pfn_median_weights"] for alpha in alphas]
    grid += [(0, 1, alpha) for alpha in alphas]
    write(OUT / "grid.json", [dict(median_weight=w, ridge_weight=a, ridge_alpha=l) for w, a, l in grid])
    started = time.perf_counter()
    outcomes, scores, rankings = [], [], []
    for number, split in enumerate(splits, 1):
        seed = split["seed"]
        train, valid, test = (np.array(split[key]) for key in ("train", "validation", "test"))
        scaler = StandardScaler().fit(extra[train])

        def design(index):
            return sparse.hstack([features[index], sparse.csr_matrix(scaler.transform(extra[index]))], format="csr")

        train_x, valid_x = design(train), design(valid)
        ridge = {alpha: Ridge(alpha=alpha, solver="lsqr", tol=1e-7).fit(train_x, y[train]) for alpha in alphas}
        ridge_val = {alpha: model.predict(valid_x) for alpha, model in ridge.items()}
        model = backend.Regressor.create_default_for_version(backend.ModelVersion.V3_5, **params)
        model.fit(mixed_frame(codes[train], extra[train]), y[train])

        def predict(index):
            with torch.inference_mode():
                full = model.predict(mixed_frame(codes[index], extra[index]), output_type="full")
            predictions = np.array([full["mean"], full["median"]], dtype=float)
            assert predictions.shape == (2, len(index)) and np.isfinite(predictions).all()
            return predictions

        valid_mean, valid_median = predict(valid)
        valid_candidates = np.array([
            (1 - a) * ((1 - w) * valid_mean + w * valid_median) + a * ridge_val.get(alpha, 0)
            for w, a, alpha in grid
        ])
        validation_spearman = spearman(y[valid], valid_candidates)
        assert np.isfinite(validation_spearman).all()
        winner = int(np.argmax(validation_spearman))
        w, a, alpha = grid[winner]
        rankings.extend(dict(seed=seed, candidate=i, validation_spearman=float(value), selected=i == winner)
                        for i, value in enumerate(validation_spearman))
        write(cells_dir / f"{seed}_selection.json", dict(seed=seed, candidate=winner,
              median_weight=w, ridge_weight=a, ridge_alpha=alpha,
              validation_spearman=float(validation_spearman[winner])))

        test_mean, test_median = predict(test)
        ridge_test = ridge[alpha].predict(design(test)) if alpha is not None else 0
        tuned = (1 - a) * ((1 - w) * test_mean + w * test_median) + a * ridge_test
        with np.load(BASE / "cells" / f"all_sources_{seed}_full_train.npz", allow_pickle=False) as prior:
            assert np.array_equal(prior["test"], test) and np.array_equal(prior["truth"], y[test])
            old_mean = prior["mean"].copy()
        np.savez_compressed(cells_dir / f"{seed}.npz", train=train, validation=valid, test=test,
                            validation_truth=y[valid], validation_candidates=valid_candidates,
                            test_truth=y[test], test_ids=ids[test], test_tuned=tuned,
                            test_mean=test_mean, test_median=test_median, test_previous_mean=old_mean)
        for label, pred in [("tuned_70", tuned), ("fixed_70", test_mean),
                            ("native_median_70", test_median), ("fixed_85", old_mean)]:
            for scope in ["all", *sorted(set(source))]:
                mask = np.ones(len(test), dtype=bool) if scope == "all" else source[test] == scope
                scores.append(dict(seed=seed, variant=label, source=scope, test_rows=int(mask.sum()),
                                   **metrics(y[test][mask], pred[mask], ids[test][mask])))
        outcomes.append(dict(seed=seed, train_rows=len(train), validation_rows=len(valid), test_rows=len(test),
                             winner=winner, median_weight=w, ridge_weight=a, ridge_alpha=alpha,
                             validation_spearman=float(validation_spearman[winner]),
                             fixed_validation_spearman=float(validation_spearman[0]),
                             **metrics(y[test], tuned, ids[test])))
        pd.DataFrame(outcomes).to_csv(args.output, index=False)
        write(OUT / "progress.json", dict(completed=number, total=len(splits), last_seed=seed,
              wall_seconds=time.perf_counter() - started))
        print(f"{number}/{len(splits)} seed={seed} grid={winner}", flush=True)
        del model
        torch.cuda.empty_cache()
    pd.DataFrame(scores).to_csv(OUT / "test_metrics.csv", index=False)
    pd.DataFrame(rankings).to_csv(OUT / "validation_grid.csv", index=False)
    write(OUT / "execution_complete.json", dict(status="COMPLETE", splits=len(splits),
          tabpfn_fits=len(splits), tabpfn_predictions=2 * len(splits), ridge_fits=len(alphas) * len(splits),
          wall_seconds=time.perf_counter() - started))


if __name__ == "__main__":
    main()
