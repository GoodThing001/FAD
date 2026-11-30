"""Smoke test for the dual-rule scorer: build a two-file input and run it once."""
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path('/home/hzeng/project/FAD_clean/workspaces/FAD_SPEARMAN055_20261110')
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

POOLED = ROOT / 'reports/spearman055_20261110/pooled3383_20261113'
G5_INPUT = ROOT / 'reports/spearman055_20261110/group5_20261123/input/group5_new_unique_2361.csv'
G5_FEATURES = ROOT / 'reports/spearman055_20261110/group5_20261123/features/group5_mj.npz'
WORK = ROOT / 'reports/spearman055_20261110/group5_release_smoke_20261124'
CONTEXT_ROWS = 800
QUERY_ROWS = 60


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    prior = pd.read_csv(POOLED / 'dataset.csv', encoding='utf-8-sig')
    group = pd.read_csv(G5_INPUT, encoding='utf-8-sig').sort_values('candidate_id').reset_index(drop=True)
    with np.load(POOLED / 'features.npz', allow_pickle=False) as base:
        base_extra = base['extra'].astype(np.float64)
        assert np.array_equal(base['candidate_id'].astype(str), prior.candidate_id.to_numpy(str))
    with np.load(G5_FEATURES, allow_pickle=False) as group_features:
        group_extra = group_features['extra'].astype(np.float64)
        assert np.array_equal(group_features['candidate_id'].astype(str), group.candidate_id.to_numpy(str))
    table = pd.DataFrame(dict(
        candidate_id=list(prior.candidate_id) + list(group.candidate_id),
        Sequence=list(prior.Sequence) + list(group.Sequence),
        gbsa=list(prior.gbsa) + list(group.gbsa),
        subopt_proxy_mass_gap1=np.concatenate([base_extra[:, 0], group_extra[:, 0]]),
        subopt_wt_stem_00=np.concatenate([base_extra[:, 1], group_extra[:, 1]])))
    context = table.iloc[:CONTEXT_ROWS]
    query = table.iloc[CONTEXT_ROWS:CONTEXT_ROWS + QUERY_ROWS].drop(columns=['gbsa'])
    context.to_csv(WORK / 'context.csv', index=False, encoding='utf-8-sig')
    query.to_csv(WORK / 'query.csv', index=False, encoding='utf-8-sig')
    completed = subprocess.run([sys.executable, '-B', 'tools/score_gbsa_dual_20261124.py',
                                str(WORK / 'context.csv'), str(WORK / 'query.csv'),
                                str(WORK / 'out.csv')], capture_output=True, text=True)
    print(completed.returncode)
    print(completed.stdout[-2000:])
    print(completed.stderr[-2000:])
    output = pd.read_csv(WORK / 'out.csv', encoding='utf-8-sig')
    print(json.dumps(dict(rows=int(len(output)), shortlist=int(output.shortlist_median_top20.sum()),
                          columns=list(output.columns)), ensure_ascii=False))


if __name__ == '__main__':
    main()
