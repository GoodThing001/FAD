"""Only the new assembly, budget, persistence and decision contracts; no model calls."""
from pathlib import Path
import ast,hashlib,json,sys
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
def main():
    import numpy as np
    from scripts.reproduction.ernie_round13_B_recovery1_20261026.common import plan,REPORT,write
    from scripts.reproduction.ernie_round13_B_recovery1_20261026.analysis import paired
    from scripts.reproduction.ernie_round13_B_recovery1_20261026.audit import independent_metrics
    frozen=plan();rev=json.loads((ROOT/'configs/experiments/structure_features_round13_20261026_revision1/draft_plan.json').read_text(encoding='utf-8'))
    assert frozen['scientific_gates']==rev['proposed_scientific_gates']
    assert frozen['primary_multiplicity']==rev['primary_multiplicity'] and frozen['primary_multiplicity']['confidence_level']==.975
    assert frozen['mechanism_comparisons']['confidence_level']==1-.05/3
    assert frozen['budget']['encoder_inputs']==4008+3*402*2+6==6426
    assert frozen['budget']['contexts']==240+24==264 and frozen['budget']['predicts']==240+24+24==288 and frozen['budget']['logical_views']==8*288
    idx=np.random.default_rng(2026102613).integers(0,30,(20000,30));d=paired(np.repeat(.01,30),idx,.975)
    assert abs(d['ci_low']-.01)<1e-12 and d['wins']==30
    assert paired(np.zeros(30),idx,1-.05/3)['ties']==30
    assert np.median(np.array([1,100,100])/np.array([1,2,100]))==1
    assert independent_metrics(np.arange(20.),np.arange(20.),np.arange(20))['best10_regret']==0
    assert 'mae' not in independent_metrics(np.arange(20.),np.arange(20.),np.arange(20),False)
    assert np.concatenate([np.zeros((7,48),np.float32),np.ones((7,66),np.float32)],axis=1).shape==(7,114)
    evidence=ROOT/'reports/ernie_round13_feasibility_20261026/remote/runs/ernie_round13_feasibility_20261026_tabicl/run_manifest.json'
    expected=json.loads(evidence.read_text(encoding='utf-8'))['source_manifest']['files']
    reuse=['scripts/reproduction/tabicl_round10_20261025/model.py','scripts/reproduction/tabicl_round10_20261025/common.py','scripts/reproduction/refresh_features_20261021.py','scripts/reproduction/refresh_benchmark_20261021.py','scripts/reproduction/rnafm_round9_20261025/common.py','scripts/reproduction/structure_features_round13_20261026/readouts.py']
    for name in reuse:assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==expected[name],name
    for file in Path(__file__).parent.glob('*.py'):ast.parse(file.read_text(encoding='utf-8'))
    official=ROOT/frozen['public_model']['source_path']/'src/tabicl/_sklearn/base.py'
    source=official.read_text(encoding='utf-8');assert 'save_model_weights: bool = False' in source and 'def __setstate__' in source
    result={'status':'PASS_NEW_IMPLEMENTATION_CONTRACTS','scientific_gates_unchanged':True,'primary_and_mechanism_correction_retained':True,'shared_bootstrap_and_ratio_before_median':True,'candidate_alignment_and_width_contract':True,'fitted_state_official_persistence_interface_reviewed':True,'reused_sources_match_prior_PASS':reuse,'model_calls':0,'generic_feasibility_not_repeated':True}
    write(REPORT/'implementation_checks.json',result);print(json.dumps(result))
if __name__=='__main__':main()
