"""Summarize paired 100-seed reference-feature confirmation results."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'evidence/refresh_20261021/runs/refresh20261021_reference_confirmation'
AUDIT = ROOT / 'reports/dataset_refresh_20261021/refresh20261021_reference_confirmation_prediction_audit.json'
OUT = ROOT / 'reports/dataset_refresh_20261021/reference_confirmation_paired_20261022.json'


def main() -> None:
    audit = json.loads(AUDIT.read_text(encoding='utf-8'))
    assert audit['status'] == 'PASS' and audit['predictions_verified'] == 400
    m = pd.read_csv(RUN / 'metrics.csv')
    assert len(m) == 400 and m.seed.nunique() == 100
    baseline = m.loc[m.features == 'PKWE'].set_index('seed').sort_index()
    assert len(baseline) == 100
    rng = np.random.default_rng(22022)
    result = {'source_run': RUN.name, 'audit_status': 'PASS', 'seeds': 100,
              'baseline': {'recipe': 'ET+PKWE', 'mean_spearman': float(baseline.spearman.mean())},
              'paired_comparisons': []}
    for feature in ('PKWEHD', 'PKWED', 'PKWEH'):
        arm = m.loc[m.features == feature].set_index('seed').sort_index()
        assert np.array_equal(arm.index.to_numpy(), baseline.index.to_numpy())
        delta = (arm.spearman - baseline.spearman).to_numpy(float)
        assert np.isfinite(delta).all()
        draws = rng.choice(delta, size=(20000, len(delta)), replace=True).mean(axis=1)
        result['paired_comparisons'].append({
            'recipe': f'ET+{feature}', 'baseline': 'ET+PKWE',
            'mean_spearman': float(arm.spearman.mean()),
            'baseline_mean_spearman': float(baseline.spearman.mean()),
            'mean_delta': float(delta.mean()),
            'bootstrap_95ci': np.quantile(draws, [.025, .975]).tolist(),
            'wins': int((delta > 1e-12).sum()),
            'ties': int((abs(delta) <= 1e-12).sum()),
            'losses': int((delta < -1e-12).sum()),
        })
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
