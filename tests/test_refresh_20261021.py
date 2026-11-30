"""Data retirement, feature independence, and test-target isolation contracts."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import pytest
import subprocess,sys
from scripts.reproduction.refresh_features_20261021 import sequence_blocks,feature_combinations,combine
from scripts.reproduction.refresh_benchmark_20261021 import fit_cell
from scripts import run_experiment as runner
ROOT=Path(__file__).resolve().parents[1]

def test_active_registry_and_retired_guard():
    p,d=runner.resolve_dataset({})
    assert d=='fad_latest_20261021' and p.name=='dataset.csv'
    assert runner.sha256(p).upper()==runner.registry_hash()
    with pytest.raises(ValueError,match='Retired'):
        runner.resolve_dataset({'dataset_id':'proxy2000_v2_full'})
    with pytest.raises(ValueError,match='differs'):
        runner.resolve_dataset({'dataset_id':d,'arguments':{'data':'data/some_other.csv'}})

def test_no_old_coordinates_or_target_columns():
    df=pd.read_csv(ROOT/'data/latest_20261021/dataset.csv');b,n=sequence_blocks(df.Sequence.iloc[:30])
    assert {k:v.shape[1] for k,v in b.items()}=={'P':596,'K':84,'W':192,'E':1056}
    assert len(feature_combinations())==15 and len(feature_combinations(True))==16
    assert all(np.isfinite(v).all() for v in b.values())
    assert all(not any(c in s.lower() for c in ['gbsa','dock','label','gap']) for cols in n.values() for s in cols)
    with pytest.raises(ValueError,match='149nt'):
        sequence_blocks(['A'*141])

def test_test_labels_do_not_change_predictions_or_selection(tmp_path):
    df=pd.read_csv(ROOT/'data/latest_20261021/dataset.csv').iloc[:80];b,n=sequence_blocks(df.Sequence)
    y=df.gbsa.to_numpy();ids=df.candidate_id.to_numpy();tr=np.arange(60);te=np.arange(60,80)
    dirs=[tmp_path/'a',tmp_path/'b']
    for d in dirs:d.mkdir()
    recipe={'model':'Ridge','features':'PKWE','selector':'spearman','target':'winsor'}
    a=fit_cell(recipe,b,n,y,ids,tr,te,17,'test',dirs[0])
    changed=y.copy();changed[te]=np.linspace(-10000,10000,len(te))
    z=fit_cell(recipe,b,n,changed,ids,tr,te,17,'test',dirs[1])
    assert a['selected_features']==z['selected_features']
    assert np.array_equal(pd.read_csv(dirs[0]/a['prediction_file']).prediction,pd.read_csv(dirs[1]/z['prediction_file']).prediction)

def test_archive_hashes_preserved():
    manifest=json.loads((ROOT/'data/archive/retired_20261021/manifest.json').read_text())
    assert manifest['permanent_deletions']==0 and len(manifest['files'])>0
    for f in manifest['files']:
        assert runner.sha256(ROOT/f['archive_path'])==f['sha256']
        assert not (ROOT/f['old_path']).exists()

def test_old_experiment_cannot_claim_new_data_hash():
    p=subprocess.run([sys.executable,str(ROOT/'scripts/run_experiment.py'),
                      'configs/experiments/loop_prospective_park.json'],capture_output=True,text=True)
    assert p.returncode!=0 and 'predates the dataset reset' in p.stderr

def test_retired_resume_does_not_mutate_evidence(tmp_path,monkeypatch):
    fake=tmp_path/'runs/old';(fake/'checkpoints').mkdir(parents=True)
    (tmp_path/'data').mkdir();(tmp_path/'data/active_dataset.json').write_text('{}')
    (tmp_path/'dummy.py').write_text('pass')
    (fake/'config.json').write_text(json.dumps({'entrypoint':'dummy.py','arguments':{}}))
    (fake/'checkpoints/state.json').write_text('{}');(fake/'PARKED').write_text('history')
    monkeypatch.setattr(runner,'PROJECT_ROOT',tmp_path)
    with pytest.raises(ValueError,match='Retired pre-reset'):
        runner.resume_run('old',None)
    assert (fake/'PARKED').read_text()=='history'
