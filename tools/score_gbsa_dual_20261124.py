"""Score a query set with the frozen dual-rule recipe (runs in the TabPFN env).

One fit of the frozen P_B/MJ recipe; two orderings are produced from the same
predictive distribution:

  ranking_mean    global ordering and D0-scope reporting (acceptance A2)
  ranking_median  final shortlist of 20 candidates (acceptance A1)

Usage (server, frozen environment):
  CUDA_VISIBLE_DEVICES=0 /home/hzeng/envs/tabpfn35_native_20261028/bin/python -B \
      tools/score_gbsa_dual_20261124.py context.csv query.csv out.csv

Both CSVs need candidate_id, Sequence and the two frozen NUPACK columns
(subopt_proxy_mass_gap1, subopt_wt_stem_00); the context also needs gbsa. A gbsa
column in the query file is used only for the optional self-check block.
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path('/home/hzeng/project/FAD_clean/workspaces/FAD_SPEARMAN055_20261110')
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from scipy.stats import rankdata, pearsonr

from scripts.reproduction.spearman055_20261110 import pfn_subopt_stem2 as stem2
from scripts.reproduction.spearman055_20261110.pfn_group36 import _load_backend, estimator_parameters
from scripts.reproduction.spearman055_20261110.common import read

POSITIONS = (115, 116, 117, 118, 119, 133, 134, 135, 136, 137, 138, 139)
ASSETS = ROOT / 'configs/experiments/spearman055_20261110/assets.json'
REQUIRED_COLUMNS = ('candidate_id', 'Sequence', 'subopt_proxy_mass_gap1', 'subopt_wt_stem_00')
TAKE = 20


def codes_of(table):
    sequences = table['Sequence'].astype(str).tolist()
    for sequence in sequences:
        if len(sequence) != 149 or set(sequence) - set('ACGU'):
            raise SystemExit('every row needs a 149 nt ACGU sequence')
    return np.asarray([['ACGU'.index(s[p - 1]) for p in POSITIONS] for s in sequences], dtype=np.uint8)


def main():
    if len(sys.argv) < 4:
        raise SystemExit(__doc__)
    context_path, query_path, output_path = [Path(item) for item in sys.argv[1:4]]
    assets = read(ASSETS)
    spec, identity = assets['TabPFN'], Path(assets['identity_root'])
    backend, identity_info = _load_backend(dict(
        source_path=str((identity / spec['source_path']).resolve(strict=True)),
        weight_path=str((identity / spec['weight_path']).resolve(strict=True))))
    torch = backend.torch
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    context = pd.read_csv(context_path, encoding='utf-8-sig')
    query = pd.read_csv(query_path, encoding='utf-8-sig')
    for name, table in (('context', context), ('query', query)):
        missing = [column for column in REQUIRED_COLUMNS if column not in table.columns]
        if missing:
            raise SystemExit(f'{name} is missing {missing}')
    if 'gbsa' not in context.columns:
        raise SystemExit('the context needs a gbsa column')
    if set(context.candidate_id) & set(query.candidate_id):
        raise SystemExit('context and query must not share candidate ids')

    context_extra = np.column_stack((context['subopt_proxy_mass_gap1'].to_numpy(float),
                                     context['subopt_wt_stem_00'].to_numpy(float)))
    query_extra = np.column_stack((query['subopt_proxy_mass_gap1'].to_numpy(float),
                                   query['subopt_wt_stem_00'].to_numpy(float)))
    x = stem2.mixed_frame(codes_of(context), context_extra)
    query_frame = stem2.mixed_frame(codes_of(query), query_extra)

    model = backend.Regressor.create_default_for_version(backend.ModelVersion.V3_5, **estimator_parameters(backend))
    model.fit(x, context['gbsa'].to_numpy(float))
    with torch.inference_mode():
        full = model.predict(query_frame, output_type='full', quantiles=[0.1, 0.25, 0.5, 0.75, 0.9])
    mean = np.asarray(full['mean'], dtype=np.float64)
    median = np.asarray(full['median'], dtype=np.float64)

    output = pd.DataFrame(dict(
        candidate_id=query['candidate_id'].astype(str),
        prediction_mean=mean,
        prediction_median=median,
        ranking_mean=rankdata(mean),
        ranking_median=rankdata(median),
    ))
    output['shortlist_median_top20'] = output['ranking_median'] <= TAKE
    output = output.sort_values('ranking_median').reset_index(drop=True)
    output.to_csv(output_path, index=False, encoding='utf-8-sig')

    receipt = dict(rows_context=int(len(context)), rows_query=int(len(query)),
                   shortlist=int(output['shortlist_median_top20'].sum()),
                   rules=dict(global_ordering='prediction_mean', shortlist='prediction_median',
                              acceptance_reference='docs/汇报/验收口径变更与双指标冻结_20261124.md'),
                   model_identity=identity_info, output=str(output_path))
    if 'gbsa' in query.columns:
        truth = query['gbsa'].to_numpy(float)
        receipt['self_check'] = dict(
            spearman_mean=float(pearsonr(rankdata(truth), rankdata(mean)).statistic),
            spearman_median=float(pearsonr(rankdata(truth), rankdata(median)).statistic))
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
