"""Consolidate verified label sources for the fixed-model evaluation."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TAG = 'group5_final_20261129'
OUT = ROOT / 'data/prepared/fad_5744_group5_20261129'
REPORT = ROOT / 'reports' / TAG


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT / 'dataset.csv').exists()
    REPORT.mkdir(parents=True, exist_ok=True)
    supplied = Path('C:/Users/mmc/OneDrive/桌面/group5-gbsa.xlsx')
    archived = ROOT / 'data/measurement_returns/group5_20261123/source/group5-gbsa.xlsx'
    assert supplied.read_bytes() == archived.read_bytes()
    wb = openpyxl.load_workbook(supplied, read_only=True, data_only=True)
    raw = pd.DataFrame(list(wb.active.values)[1:], columns=list(next(wb.active.values)))
    g = pd.read_csv(ROOT / 'data/measurement_returns/group5_20261123/new_unique_2361.csv')
    assert len(raw) == len(g) == 2361
    raw_map = dict(zip(raw['Seqence'].str.strip().str.upper(), raw['MMGBSA'].astype(float)))
    assert len(raw_map) == 2361
    assert all(raw_map[s] == y for s, y in zip(g.Sequence, g.gbsa))
    sources = {
        'D0': 'data/latest_20261021/dataset.csv',
        'N': 'data/experiments/real_label_gain_20261109/N.csv',
        'S': 'data/experiments/real_label_gain_20261109/S.csv',
        'R': 'data/measurement_returns/v2_20261109/sealed_R/returned_100.csv',
        'G5': 'data/measurement_returns/group5_20261123/new_unique_2361.csv',
    }
    reference = json.loads((ROOT / 'data/latest_20261021/reference.json').read_text(encoding='utf-8-sig'))
    sequence = reference.get('reference_sequence', reference.get('sequence'))
    positions = [115,116,117,118,119,133,134,135,136,137,138,139]
    invariant = [i for i in range(149) if i + 1 not in positions]
    tables, catalogue = [], []
    for name, path in sources.items():
        t = pd.read_csv(ROOT / path)
        t = t[['candidate_id', 'Sequence', 'gbsa']].copy()
        t['source'] = name
        t['source_path'] = path
        assert np.isfinite(t.gbsa).all() and t.Sequence.is_unique
        assert all(len(s) == 149 and set(s) <= set('ACGU') and all(s[i] == sequence[i] for i in invariant) for s in t.Sequence)
        catalogue.append(dict(source=name, rows=len(t), A_families=t.Sequence.str[114:119].nunique(),
                              B_families=t.Sequence.str[132:139].nunique(), gbsa_mean=float(t.gbsa.mean()),
                              gbsa_std=float(t.gbsa.std()), path=path))
        tables.append(t)
    all_data = pd.concat(tables, ignore_index=True)
    assert len(all_data) == all_data.Sequence.nunique() == all_data.candidate_id.nunique() == 5744
    all_data.to_csv(OUT / 'dataset.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(catalogue).to_csv(OUT / 'sources.csv', index=False, encoding='utf-8-sig')
    manifest = dict(dataset_id='fad_5744_group5_20261129', rows=5744, sources=catalogue,
                    protocol_id='FAD_D0_MMGBSA_COMPATIBLE_20261109', compatibility='USER_CONFIRMED_20261129',
                    R_status='ordinary historical labelled data per current 20261124 research state; no external-test claim',
                    sequence_length=149, mutable_positions_1based=positions, target='gbsa',
                    source_workbook_identical_to_registered=True, new_measurements_ingested=0,
                    duplicate_sequences=0, contradictory_labels=0, active_pointer_changed=False)
    write(OUT / 'manifest.json', manifest)
    registry = ROOT / 'data/registry.csv'
    with registry.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        fields, old = reader.fieldnames, list(reader)
    assert manifest['dataset_id'] not in {r['dataset_id'] for r in old}
    row = dict(dataset_id=manifest['dataset_id'], status='prepared_evaluation', role='combined_labelled_sources',
               rows=5744, columns=6, sha256=hashlib.sha256((OUT / 'dataset.csv').read_bytes()).hexdigest().upper(),
               source_path=(OUT / 'dataset.csv').relative_to(ROOT).as_posix(), mfe_engine='NUPACK_cached_MJ',
               notes='D0+N+S+R+G5; source-traced; same protocol confirmed; frozen evaluation 20261129')
    with registry.open('a', encoding='utf-8', newline='') as f:
        csv.DictWriter(f, fieldnames=fields, lineterminator='\n').writerow(row)
    plan = dict(tag=TAG, date='2026-11-29', dataset_id=manifest['dataset_id'],
        data=row['source_path'], model_recipe='reports/group5_release_20261124/recipe.json',
        model='frozen TabPFN3.5 C12+NUPACK M/J, FP32, 8 views, model seed 20261030',
        optimisation=False, worker_count=1, blas_threads=1,
        tasks={
            'pooled_bridge': dict(seeds=[112900001,112900100], n_splits=100,
                test='same source-stratified old3383 70/15/15 test508; train+valid sorted2875',
                arms=['base_3383', 'plus_G5'], G5='all2361 training-only'),
            'all_sources': dict(seeds=[112901001,112901100], n_splits=100,
                test='15 percent source-stratified holdout from5744, includingG5',
                arms=['full_train'], tuning='none'),
            'old_same_budget': dict(seeds=[171001,171030], n_splits=30,
                test='exact D0 original split401, same order', base_train=1603,
                donor_pool='N900+S379+R100+G52361; 3740 disjoint sequences', budget=900,
                arms=['D0_only','uniform_900','matched_900','all_extra'],
                match_rule='A seen in D0_train first, then minimum site-Hamming to D0_train, RNG tie-break; never use query or donor labels'),
        },
        metrics=['spearman','pearson','kendall_tau','MAE','RMSE','R2','top10_recall',
                 'hits20','precision20','enrichment20','best10_regret','top20_true_gbsa_mean'],
        decision_rules=dict(ranking='native mean', shortlist='native median; also report mean shortlist'),
        inference='query whole task batch; no test labels passed to model or selection',
        statistics=dict(bootstrap_draws=20000, intervals='paired split bootstrap95%; fixed-table split variation',
                        old_comparisons='matched-uniform is the preregistered primary contrast; other comparisons descriptive'),
        outputs='all cell predictions and actual splits, per-source metrics, summary, reusable full5744 context and fitted model',
        fit_budget=421, predict_budget=420,
        limitations=['historical finite-pool replay; no blind external test',
                     'new seeds do not create new independent datasets',
                     'matched selection changes A composition and neighbourhood jointly; no causal attribution to a single factor'])
    write(ROOT / 'configs/experiments' / TAG / 'protocol.json', plan)
    write(ROOT / 'configs/experiments' / TAG / 'execute.json', dict(name=TAG,
        dataset_id=manifest['dataset_id'], entrypoint='tools/run_group5_final_20261129.py',
        arguments={}, acceptance=dict(expected_rows=420, expect_marker='DONE', expect_exit_code=0)))
    write(REPORT / 'data_admission.json', manifest)
    print(json.dumps(manifest, ensure_ascii=False))


if __name__ == '__main__':
    main()
