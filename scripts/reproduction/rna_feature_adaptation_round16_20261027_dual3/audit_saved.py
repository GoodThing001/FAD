"""Independent numeric and coverage audit; never constructs a model."""
import json
import numpy as np
import pandas as pd
from .features import OUT,ROOT,POSITIONS,words,RANGES
from .prepare import write


def main():
    z=np.load(OUT/'features_canonical.npz');x=z['extra'];ids=z['feature_ids'].tolist();ix={k:i for i,k in enumerate(ids)}
    cat=pd.read_csv(OUT/'feature_catalog_canonical_generated.csv').fillna('')
    b=json.loads((OUT/'call_budget.json').read_text(encoding='utf-8'))
    assert x.shape==(2004,b['C']) and z['P'].shape==(2004,48)
    assert np.isfinite(x).all() and np.isfinite(z['P']).all()
    assert cat.loc[cat.alias_of=='','feature_id'].tolist()==ids
    seq=pd.read_csv(ROOT/'data/latest_20261021/dataset.csv',usecols=['candidate_id','Sequence'])
    assert np.array_equal(z['candidate_id'],seq.candidate_id)
    assert np.array_equal(z['P'].reshape(2004,12,4).argmax(2),z['codes'])
    assert np.all(z['P'].reshape(2004,12,4).sum(2)==1)
    maximum_row_error=0.;maximum_symmetry_error=0.
    for i,s in enumerate(seq.Sequence):
        raw=np.load(OUT/'raw_structure'/f'{i:04d}.npz');p=raw['pairs']
        assert str(raw['Sequence'])==s and p.shape==(149,149) and len(str(raw['dot']))==149
        maximum_row_error=max(maximum_row_error,float(abs(p.sum(1)-1).max()))
        maximum_symmetry_error=max(maximum_symmetry_error,float(abs(p-p.T).max()))
        assert p.min()>=-1e-10 and p.max()<=1+1e-10 and np.isfinite(p).all()
    assert maximum_row_error<1e-6 and maximum_symmetry_error<1e-6
    max_partition_error=0.
    for region,(a,c) in RANGES.items():
        for k in [2,3]:
            for w in words(k):
                actual=sum(x[:,ix[f'MS_{region}_{state}_{w}']] for state in ['stem','unpaired','boundary'])
                expected=np.array([sum(s[j:j+k]==w for j in range(a,c-k+1))/(c-a-k+1) for s in seq.Sequence])
                error=float(abs(actual-expected).max());max_partition_error=max(max_partition_error,error)
                assert error<2e-7
    for k in [2,3,4]:
        gain=x[:,[ix['MC_gain_'+w] for w in words(k)]].sum(1)
        loss=x[:,[ix['MC_loss_'+w] for w in words(k)]].sum(1)
        assert np.array_equal(gain,loss)
    target=np.random.default_rng(202610271602).standard_normal(2004)[:1603].astype(np.float32).astype(np.float64)
    predictions=[]
    for name in ['P','single','max_AF']:
        f=np.load(OUT/'widths'/name/'prediction.npz');stats=np.load(OUT/'widths'/name/'target_stats.npz')
        assert f['prediction'].shape==(401,) and f['raw_views'].shape==(8,401)
        assert np.isfinite(f['prediction']).all() and np.allclose(f['raw_views'].mean(0),f['prediction'],atol=1e-5,rtol=1e-5)
        assert np.allclose(stats['actual_mean'],[target.mean()],atol=1e-12,rtol=1e-12)
        assert np.allclose(stats['actual_scale'],[target.std()],atol=1e-12,rtol=1e-12)
        assert np.array_equal(stats['actual_mean'],stats['expected_mean']) and np.array_equal(stats['actual_scale'],stats['expected_scale'])
        predictions.append({'width_name':name,'rows':401,'eight_view_reconstruction':'PASS','statistics_reference':'PASS'})
    ledger=json.loads((OUT/'call_ledger.json').read_text(encoding='utf-8'))
    assert ledger['attempts']['native_finetunes']==0 and ledger['attempts']['optimizer_updates']==0
    assert ledger['attempts']['width_contexts']==4 and ledger['completed']['width_predicts']==3
    assert ledger['attempts']['D_contexts']==1 and ledger['attempts']['external_predicts']==1
    assert ledger['completed']['external_predicts']==0 and ledger['completed']['logical_prediction_views']==24
    assert all(ledger['attempts'][k]<=b['technical_caps'][k] for k in ledger['attempts'])
    for name in ['ALL','canonical_ALL']:
        resource=json.loads((OUT/'resources'/('width_'+name+'.json')).read_text())
        assert resource['returncode']==-9 and resource['full_GPU_process_peak_GiB']>16
        assert not (OUT/'widths'/name/'prediction.npz').exists()
    assert b['formal_caps']['fixed_outer_contexts']==60*b['unique_fixed_recipes']
    assert b['formal_caps']['inner_selection_contexts']==120*(b['G']+1)
    assert not (OUT/'development_progress.json').exists()
    result={'status':'PASS_COMPLETED_ARTIFACTS_ONLY','round_completion':'NOT_COMPLETE_RESOURCE_FEASIBILITY',
      'scope':'raw NUPACK arrays, exact aliases, deterministic feature rules, completed synthetic predictions, call accounting',
      'additional_model_calls':0,'raw_sequences_checked':2004,'canonical_numeric_columns_checked':b['C'],
      'global_constant_canonical_columns':int((np.ptp(x,axis=0)==0).sum()),
      'max_pair_row_sum_error':maximum_row_error,'max_pair_symmetry_error':maximum_symmetry_error,
      'max_motif_structure_partition_error':max_partition_error,'completed_synthetic_predictions':predictions,
      'actual_gbsa_outer_predictions':0,'native_adaptation_verification':'NOT_EXECUTED',
      'full_width_predictions':'RESOURCE_FAILURE_NO_COMPLETE_OUTPUT',
      'no_scientific_gain_or_loss_estimated':True}
    write(OUT/'independent_audit.json',result);print(json.dumps(result))


if __name__=='__main__':main()
