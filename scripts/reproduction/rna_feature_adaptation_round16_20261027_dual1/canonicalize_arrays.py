"""Resolve proven stacking aliases in saved arrays without model or fold calls."""
import sys,json,time
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from scripts.reproduction.rna_feature_adaptation_round16_20261027_dual1.features import OUT


def main():
    started=time.perf_counter();catalog=pd.read_csv(OUT/'feature_catalog.csv').fillna('')
    old=np.load(OUT/'features.npz');lookup={k:i for i,k in enumerate(old['feature_ids'].tolist())}
    groups=json.loads((OUT/'groups.json').read_text(encoding='utf-8'));cols=groups['extra_columns']
    verified=[]
    for row in catalog.itertuples():
        if row.alias_of and row.feature_id in lookup:
            assert np.array_equal(old['extra'][:,lookup[row.feature_id]],old['extra'][:,lookup[row.canonical_id]])
            verified.append({'alias':row.feature_id,'canonical':row.canonical_id,'rule':row.formula})
    assert len(verified)==20 and old['extra'].shape[1]-len(cols)==20
    x=old['extra'][:,[lookup[c] for c in cols]]
    np.savez_compressed(OUT/'features_canonical.npz',P=old['P'],extra=x,feature_ids=np.array(cols),codes=old['codes'],candidate_id=old['candidate_id'])
    values={k:bool(np.ptp(x[:,j])==0) for j,k in enumerate(cols)}
    catalog['global_constant']=catalog.canonical_id.map(values)
    catalog.to_csv(OUT/'feature_catalog_canonical_generated.csv',index=False,encoding='utf-8-sig')
    (OUT/'canonical_array_checks.json').write_text(json.dumps({'status':'PASS_MATHEMATICAL_ALIAS_ARRAY_CHECKS','verified_aliases':verified,
          'raw_extra_columns':int(old['extra'].shape[1]),'canonical_extra_columns':len(cols),'ALL_width':48+len(cols),
          'global_constant_canonical_columns':sum(values.values()),'labels_read':False,'model_calls':0,'wall_seconds':time.perf_counter()-started},indent=2),encoding='utf-8')


if __name__=='__main__':main()
