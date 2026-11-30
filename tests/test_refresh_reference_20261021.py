"""Reference provenance and advancement-gate contracts; no experimental claims."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scripts.reproduction.refresh_reference_benchmark_20261021 import additional_blocks,recipes
import tools.refresh_reference_orchestrate_20261021 as workflow

ROOT=Path(__file__).resolve().parents[1]
def test_supplied_reference_has_no_mutations_and_single_change_is_local():
    ref=json.loads((ROOT/'data/latest_20261021/reference.json').read_text(encoding='utf-8'));s=ref['reference_sequence'];p=ref['mutation_positions_1based'][0]-1
    mutant=s[:p]+next(b for b in 'ACGU' if b!=s[p])+s[p+1:]
    b,n=additional_blocks([s,mutant],ref,list(range(149)))
    assert b['H'].shape==(2,21) and b['S'].shape==(2,48)
    assert not b['H'][0,:12].any() and b['H'][0,12]==0
    assert b['H'][1,:12].sum()==1 and b['H'][1,12]==1
    assert np.all(b['S'][0].reshape(12,4)[:,2:]==0)
    assert all(np.isfinite(x).all() for x in b.values())
    rs=recipes();assert len(rs)==48 and len({tuple(sorted(r.items())) for r in rs})==48

def configure(tmp_path,monkeypatch):
    report=tmp_path/'reports';report.mkdir();cfg=tmp_path/'configs/experiments/refresh_reference_20261021';cfg.mkdir(parents=True)
    (cfg/'development.json').write_text(json.dumps({'name':'development','arguments':{},'acceptance':{}}))
    monkeypatch.setattr(workflow,'ROOT',tmp_path);monkeypatch.setattr(workflow,'REPORT',report)

def frame(deltas):
    rows=[]
    for i,d in enumerate(deltas):
        for key,x in [('PKWE',.4),('PKWEH',.4+d)]:rows.append({'seed':21001+i,'model':'ET','features':key,'spearman':x})
    return pd.DataFrame(rows)

def test_positive_mean_without_positive_interval_does_not_advance(tmp_path,monkeypatch):
    configure(tmp_path,monkeypatch)
    assert workflow.select_confirmation(frame([-.05]*15+[.061]*15))==[]
    assert not (tmp_path/'configs/experiments/refresh_reference_20261021/confirmation.json').exists()

def test_confirmation_always_includes_matched_baseline(tmp_path,monkeypatch):
    configure(tmp_path,monkeypatch)
    rs=workflow.select_confirmation(frame([.01]*30))
    assert {r['features'] for r in rs}=={'PKWE','PKWEH'}
    config=json.loads((tmp_path/'configs/experiments/refresh_reference_20261021/confirmation.json').read_text())
    assert config['arguments']['seed-start']==22001 and config['arguments']['seeds']==100
    assert config['acceptance']['expected_rows']==200
