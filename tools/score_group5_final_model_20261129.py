"""Score frozen NUPACK features with the fitted 5744-row surrogate."""
import argparse
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--model-dir',type=Path,default=ROOT/'reports/group5_final_20261129/final_model')
    parser.add_argument('--query-features',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    from scripts.reproduction.spearman055_20261110.pfn_group36 import _load_backend
    from scripts.reproduction.spearman055_20261110.pfn_subopt_stem2 import mixed_frame
    assets=json.loads((ROOT/'configs/experiments/spearman055_20261110/assets.json').read_text())
    identity=Path(assets['identity_root'])
    backend,_=_load_backend(dict(source_path=str(identity/assets['TabPFN']['source_path']),
                                  weight_path=str(identity/assets['TabPFN']['weight_path'])))
    backend.torch.set_num_threads(1)
    backend.torch.backends.cuda.matmul.allow_tf32=False
    backend.torch.backends.cudnn.allow_tf32=False
    with np.load(args.query_features,allow_pickle=False) as saved:
        ids=saved['candidate_id'].astype(str)
        codes=saved['codes']
        numeric=saved['extra']
        if 'feature_ids' in saved:
            names=saved['feature_ids'].astype(str).tolist()
            numeric=numeric[:,[names.index(x) for x in ['subopt_proxy_mass_gap1','subopt_wt_stem_00']]]
    assert len(set(ids))==len(ids) and numeric.shape==(len(ids),2) and np.isfinite(numeric).all()
    model=joblib.load(args.model_dir/'fitted_model.joblib')
    with backend.torch.inference_mode():
        full=model.predict(mixed_frame(codes,numeric),output_type='full')
    mean=np.asarray(full['mean'],dtype=float)
    median=np.asarray(full['median'],dtype=float)
    assert mean.shape==median.shape==(len(ids),) and np.isfinite(mean).all() and np.isfinite(median).all()
    mean_order=np.lexsort((ids,mean))
    median_order=np.lexsort((ids,median))
    rank_mean=np.empty(len(ids),dtype=int)
    rank_median=np.empty(len(ids),dtype=int)
    rank_mean[mean_order]=np.arange(1,len(ids)+1)
    rank_median[median_order]=np.arange(1,len(ids)+1)
    pd.DataFrame(dict(candidate_id=ids,prediction_mean=mean,prediction_median=median,
        ranking_mean=rank_mean,ranking_median=rank_median,shortlist_median_top20=rank_median<=20)).to_csv(args.output,index=False)


if __name__=='__main__':
    main()
