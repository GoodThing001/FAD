"""Frozen sequence and reference feature blocks for the second representation study."""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.reproduction.refresh_features_20261021 import POSITIONS, sequence_blocks
from scripts.reproduction.refresh_reference_benchmark_20261021 import additional_blocks


def aligned_table(path: Path, sequences: pd.Series) -> pd.DataFrame:
    frame = pd.read_csv(path)
    assert frame.Sequence.is_unique and set(frame.Sequence) == set(sequences)
    return frame.set_index("Sequence").loc[sequences].reset_index()


def compact_n_columns(plan: dict) -> list[str]:
    spec = plan["feature_blocks"]["Nc"]
    columns = list(spec["global"])
    columns += [f"{field}_{position}"
                for position in spec["design_positions"]
                for field in spec["design_position_fields"]]
    columns += [f"{field}_{position}"
                for position in spec["neighbor_positions"]
                for field in spec["neighbor_position_fields"]]
    columns += list(spec["local_mfe"])
    assert len(columns) == spec["expected_columns"] == len(set(columns))
    return columns


def build_blocks(sequences: pd.Series, plan: dict, nupack_path: Path,
                 reference: dict, reference_features_path: Path,
                 reference_validation: dict) -> tuple[dict[str, np.ndarray], dict[str, list[str]]]:
    base, names = sequence_blocks(sequences)
    p = base["P"].reshape(len(sequences), 149, 4)
    pos = [position - 1 for position in POSITIONS]
    base["P12"] = p[:, pos, :].reshape(len(sequences), -1)
    names["P12"] = [f"pos{position}_{base_name}"
                    for position in POSITIONS for base_name in "ACGU"]
    base["C12"] = np.array([[sequence[position - 1] for position in POSITIONS]
                             for sequence in sequences], dtype="<U1")
    names["C12"] = [f"native_pos{position}" for position in POSITIONS]

    pairs = list(itertools.combinations(POSITIONS, 2))
    e = base["E"].reshape(len(sequences), len(pairs), 16)
    selectors = {
        "E1": [i for i, (left, right) in enumerate(pairs) if left <= 119 and right <= 119],
        "E2": [i for i, (left, right) in enumerate(pairs) if left >= 133 and right >= 133],
        "Ec": [i for i, (left, right) in enumerate(pairs) if left <= 119 and right >= 133],
    }
    assert [len(selectors[k]) for k in ("E1", "E2", "Ec")] == [10, 21, 35]
    for key, indices in selectors.items():
        base[key] = e[:, indices, :].reshape(len(sequences), -1)
        names[key] = [name for i in indices for name in names["E"][16 * i:16 * (i + 1)]]

    nupack = aligned_table(nupack_path, sequences)
    assert all(column.startswith("nupack_") for column in nupack.columns[1:])
    names["N"] = nupack.columns[1:].tolist()
    base["N"] = nupack.iloc[:, 1:].to_numpy(np.float32)
    names["Nc"] = compact_n_columns(plan)
    assert set(names["Nc"]) <= set(names["N"])
    base["Nc"] = nupack[names["Nc"]].to_numpy(np.float32)

    h, hn = additional_blocks(sequences, reference,
                              reference_validation["reference_partner_0based_self_if_unpaired"])
    base["H"], names["H"] = h["H"], hn["H"]
    d = aligned_table(reference_features_path, sequences)
    assert all(column.startswith("ref_") for column in d.columns[1:])
    base["D"] = d.iloc[:, 1:].to_numpy(np.float32)
    names["D"] = d.columns[1:].tolist()

    expected = {"P": 596, "P12": 48, "C12": 12, "K": 84, "E": 1056,
                "E1": 160, "E2": 336, "Ec": 560, "N": 521, "Nc": 51,
                "H": 21, "D": 17}
    for key, count in expected.items():
        assert base[key].shape == (len(sequences), count)
        assert len(names[key]) == count
        if key != "C12":
            assert np.isfinite(base[key]).all()
    assert set(names["E1"] + names["E2"] + names["Ec"]) == set(names["E"])
    return base, names


def load_reference(path: Path) -> dict:
    reference = json.loads(path.read_text(encoding="utf-8"))
    assert reference["length"] == 149 and reference["mutation_positions_1based"] == POSITIONS
    return reference
