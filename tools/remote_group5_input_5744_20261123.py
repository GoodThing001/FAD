"""Build the 5744 row sequence table used for the richer NUPACK features."""
import os
import sys
from pathlib import Path

ROOT = Path('/home/hzeng/project/FAD_clean/workspaces/FAD_SPEARMAN055_20261110')
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import pandas as pd

POOLED = ROOT / 'reports/spearman055_20261110/pooled3383_20261113/dataset.csv'
G5 = ROOT / 'reports/spearman055_20261110/group5_20261123/input/group5_new_unique_2361.csv'
OUT = ROOT / 'reports/spearman055_20261110/group5_rich_features_20261123/input_5744.csv'

prior = pd.read_csv(POOLED, encoding='utf-8-sig')
group = pd.read_csv(G5, encoding='utf-8-sig').sort_values('candidate_id').reset_index(drop=True)
table = pd.concat([prior[['candidate_id', 'Sequence', 'gbsa', 'source']],
                   group[['candidate_id', 'Sequence', 'gbsa']].assign(source='G5')], ignore_index=True)
assert len(table) == 5744 and table.Sequence.nunique() == 5744
OUT.parent.mkdir(parents=True, exist_ok=True)
table[['candidate_id', 'Sequence']].to_csv(OUT, index=False)
print(OUT, len(table))
