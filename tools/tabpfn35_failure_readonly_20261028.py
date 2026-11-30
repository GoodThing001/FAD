from pathlib import Path
import json,numpy as np
root=Path('/home/hzeng/project/FAD_REFRESH_20261021');out=root/'reports/tabpfn35_native_20261028';v={}
for name in ['actions/synthetic_P/original/forward_precision_actual.json','actions/synthetic_P/fitted_contract_actual.json','actions/synthetic_P/FAILED.json','actions/synthetic_P/process_resources.json','actions/synthetic_P/physical_process_cost.json','environment_lock.json','actions/synthetic_T/synthetic_comparison.json']:
    p=out/name
    if p.exists():
        a=json.loads(p.read_text())
        if 'physical_process_cost' in name:a.pop('resource_samples',None)
        v[name]=a
p=out/'actions/synthetic_P/original/prediction.npz';z=np.load(p);v['saved_numeric_observations']={k:{'shape':list(z[k].shape),'dtype':str(z[k].dtype),'finite':bool(np.isfinite(z[k]).all())} for k in z.files};v['reconstruction']={'mean_views_max_error':float(abs(z['view_means'].mean(0)-z['prediction']).max()),'prob_mean_max_error':float(abs(z['mean_bucket_probabilities']@z['bucket_means']-z['prediction']).max())}
print(json.dumps(v))
