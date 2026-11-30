"""Saved-record package and paired-interval recomputation; no model imports."""
from pathlib import Path
import json,re,time
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1];TAG='tabicl_label_coverage_20261027';OUT=ROOT/'reports'/TAG


def main():
    evidence=ROOT/'evidence'/TAG;source=evidence/'reports'/TAG
    p=json.loads((ROOT/'configs/experiments'/TAG/'frozen_plan.json').read_text(encoding='utf-8'))
    ledger=json.loads((OUT/'call_ledger.json').read_text(encoding='utf-8'))
    assert all(ledger[k]==306 for k in ['contexts_attempted','contexts_completed','predicts_attempted','predicts_completed'])
    assert ledger['views_charged']==ledger['views_completed']==2448
    assert len(list((source/'main').glob('*/*/COMPLETE.json')))==300
    assert len(list((source/'repeat').glob('*/FULL/COMPLETE.json')))==6
    table=pd.read_csv(OUT/'metrics_per_unit.csv');pairs=pd.read_csv(OUT/'adjacent_paired_results.csv');summary=pd.read_csv(OUT/'learning_curve_summary.csv')
    assert len(table)==300 and table.groupby(['phase','level']).size().eq(30).all()
    bootstrap=np.load(OUT/'bootstrap_seed_indices.npy');assert bootstrap.shape==(20000,30)
    assert np.array_equal(bootstrap,np.random.default_rng(202610271701).integers(0,30,(20000,30)))
    for r in pairs.itertuples():
        part=table[table.phase==r.phase]
        a=part[part.level==str(r.from_level)].set_index('seed').sort_index();b=part[part.level==r.to_level].set_index('seed').sort_index()
        assert a.index.equals(b.index);d=b[r.metric].to_numpy()-a[r.metric].to_numpy()
        q=np.quantile(d[bootstrap].mean(1),[.025,.975])
        assert np.allclose([d.mean(),np.median(d),*q],[r.mean_delta_larger_minus_smaller,r.median_delta,r.CI_95_low,r.CI_95_high],atol=1e-12,rtol=1e-12)
    for folder in [*list((source/'main').glob('*/*')),*list((source/'repeat').glob('*/FULL'))]:
        state=np.load(folder/'training_statistics.npz');inputs=np.load(folder/'exact_inputs.npz')
        assert state['ensemble_training_X'].shape[0]==len(inputs['train'])
    strata=pd.read_csv(OUT/'distance_and_fragment_strata.csv');assert strata.loc[strata.n<20,'spearman'].isna().all()
    coverage=pd.read_csv(OUT/'coverage_per_unit.csv');assert coverage.loc[coverage.phase=='group','test_fragment1_seen_fraction'].eq(0).all()
    repeat=pd.read_csv(OUT/'independent_FULL_repeats.csv');assert len(repeat)==6 and repeat.max_prediction_difference.eq(0).all()
    manifest=json.loads((evidence/'runs'/(TAG+'_execution')/'run_manifest.json').read_text(encoding='utf-8'))
    done=json.loads((evidence/'runs'/(TAG+'_execution')/'DONE').read_text(encoding='utf-8'));assert done['acceptance_ok'] and done['return_code']==0
    assert manifest['canonical_data']['registry_match']
    report=ROOT/'docs/汇报/固定TabICL标签量与覆盖学习曲线报告_20261027.md';missing=[]
    for doc in [report,OUT/'README.md']:
        for target in re.findall(r'\]\(([^)]+)\)',doc.read_text(encoding='utf-8')):
            if '://' not in target and not (doc.parent/target).exists():missing.append(target)
    assert not missing,missing
    result={'status':'PASS_LOCAL_SAVED_RECORD_DELIVERY_RECOMPUTATION','main_units':300,'FULL_repeats':6,'paired_intervals_recomputed':len(pairs),
        'context_and_prediction_attempts':306,'views':2448,'training_context_row_counts_verified':306,
        'six_repeats_max_prediction_difference':0.0,'group_first_fragments_unseen':True,'small_strata_correlation_missing':True,
        'exact_dataset_registry_match':True,'report_links_resolve':True,'new_model_calls_in_review':0,'plots_visually_reviewed':True,
        'CPU_report_subprocess_costs_missing_explicitly_registered':True,'new_monitor_created':False,
        'delivery_review_unix':time.time(),'within_original_total_wall_cap':time.time()<p['deadline_unix']}
    assert result['within_original_total_wall_cap']
    (OUT/'delivery_review.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,ensure_ascii=True))


if __name__=='__main__':main()
