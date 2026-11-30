"""Independent array and call-budget review, without importing any model."""
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'reports/ernie_round13_feasibility_20261026'
BASE=OUT/'remote/runs'
def main():
    result={'status':'NOT_COMPLETE','ernie':{},'tabicl':{},'model_calls_added':0}
    e=BASE/'ernie_round13_feasibility_20261026_ernie/checkpoints'
    t=BASE/'ernie_round13_feasibility_20261026_tabicl/checkpoints'
    positions=[115,116,117,118,119,133,134,135,136,137,138,139]
    em=json.loads((e/'measurement.json').read_text(encoding='utf-8'))
    tm=json.loads((t/'measurement.json').read_text(encoding='utf-8'))
    assert em['attempts']==em['completed']=={'checkpoint_load':1,'B_PT_forward':6,'random_initialization':1,'B_RND_forward':6}
    assert tm['attempts']==tm['completed']=={'context_48':1,'predict_48':3,'context_114':1,'predict_114':3}
    assert tm['attempted_logical_views']==tm['completed_logical_views']==48
    assert em['gpu_phase_seconds']+tm['gpu_phase_seconds']<=900
    result['call_budget_and_wall_review']='PASS'
    for label in ['B_PT','B_RND']:
        values=[]
        for i in range(6):
            file=e/f'{label}_{i}.npz'
            if not file.exists():break
            with np.load(file) as a:
                raw=a['matrix'].astype(np.float64)
                manual=np.asarray([.5*(raw[p,q]+raw[q,p]) for n,p in enumerate(positions) for q in positions[n+1:]],dtype=np.float32)
                assert np.array_equal(manual,a['features']) and np.isfinite(raw).all()
                values.append(a['features'].copy())
        if len(values)==6:
            assert np.allclose(values[0],values[4],atol=1e-5,rtol=1e-5)
            assert np.allclose(values[3],values[5],atol=1e-5,rtol=1e-5)
        result['ernie'][label]={'saved_forward_outputs':len(values),'readout_checked':True,'repeat_checks_complete':len(values)==6}
    for width in [48,114]:
        before=t/f'train_stats_{width}_before.npz'
        saved=[]
        for i in range(3):
            f=t/f'predict_{width}_{i}.npz'
            if not f.exists():break
            with np.load(f) as a:
                assert a['raw'].shape==(8,401) and np.isfinite(a['output']).all()
                with np.load(before) as stats:
                    inverse=a['scaled']*stats['target_scale'].reshape(-1)[0]+stats['target_mean'].reshape(-1)[0]
                    assert np.allclose(inverse,a['raw'],atol=1e-6,rtol=1e-6)
                assert np.allclose(a['raw'].mean(axis=0),a['output'],atol=1e-6,rtol=1e-6)
                saved.append(a['output'].copy())
            with np.load(before) as b,np.load(t/f'train_stats_{width}_after_{i}.npz') as after:
                assert set(b.files)==set(after.files)
                assert all(np.array_equal(b[k],after[k]) for k in b.files)
        if len(saved)>=2:assert np.allclose(saved[0],saved[1],atol=1e-5,rtol=1e-5)
        result['tabicl'][str(width)]={'saved_predictions':len(saved),'raw_view_mean_checked':True,'train_statistics_unchanged':len(saved)==3}
    if all(x['saved_forward_outputs']==6 for x in result['ernie'].values()) and all(x['saved_predictions']==3 for x in result['tabicl'].values()):result['status']='PASS_ARRAYS_AND_COMPLETENESS'
    (OUT/'independent_array_review.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result))
if __name__=='__main__':main()
