"""Load the completed fitted model and inspect its frozen schema, without scoring."""
import json
import os
from pathlib import Path
import sys

root=Path(REMOTE)
os.chdir(root)
sys.path.insert(0,str(root))
from scripts.reproduction.spearman055_20261110.pfn_group36 import _load_backend
import joblib
import pandas as pd

assets=json.loads((root/'configs/experiments/spearman055_20261110/assets.json').read_text())
identity=Path(assets['identity_root'])
backend,_=_load_backend(dict(source_path=str(identity/assets['TabPFN']['source_path']),
                              weight_path=str(identity/assets['TabPFN']['weight_path'])))
folder=root/'reports'/TAG/'final_model'
model=joblib.load(folder/'fitted_model.joblib')
context=pd.read_csv(folder/'training_context_5744.csv')
assert len(context)==context.Sequence.nunique()==5744
assert model.n_estimators_==8 and model.forced_inference_dtype_==backend.torch.float32 and not model.use_autocast_
categorical=model.inferred_feature_schema_.indices_for(backend.Modality.CATEGORICAL)
assert categorical==list(range(12))
result=dict(status='PASS',loaded_saved_model=True,training_context_rows=5744,
            n_estimators=model.n_estimators_,precision=str(model.forced_inference_dtype_),
            categorical_indices=categorical,model_fits_added=0,predictions_added=0)
(folder/'load_check.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result))
