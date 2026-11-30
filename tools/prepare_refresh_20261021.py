"""One-time, hash-audited retirement of the old dataset and import of the new workbook."""
from pathlib import Path
import csv, hashlib, json, shutil
from datetime import datetime, timezone
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(r'D:\xwechat_files\wxid_oc640zlokypg22_2d51\msg\file\2026-10\data.xlsx')
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    dest = ROOT/'data/latest_20261021'
    archive = ROOT/'data/archive/retired_20261021'
    if (dest/'manifest.json').exists():
        raise RuntimeError('Already imported; never overwrite a frozen dataset')
    df = pd.read_excel(SOURCE)
    assert df.columns.tolist() == ['Docking Score', 'MMGBSA', 'Sequence', 'LEN']
    assert not df.isna().any().any()
    seq = df.Sequence.astype(str).str.strip().str.upper().str.replace('T','U')
    assert seq.str.fullmatch('[ACGU]+').all() and seq.is_unique
    assert (seq.str.len() == pd.to_numeric(df.LEN)).all()
    out = pd.DataFrame({'candidate_id':[f'new20261021_{i+1:04d}' for i in range(len(df))],
                        'Sequence':seq, 'gbsa':pd.to_numeric(df.MMGBSA),
                        'dock':pd.to_numeric(df['Docking Score']), 'length':seq.str.len()})
    registry_path = ROOT/'data/registry.csv'
    old_registry = pd.read_csv(registry_path).fillna('')
    # Verify the historical canonical table before moving any files.
    old = ROOT/'data/proxy2000_v2/fad_proxy2000_v2_full.csv'
    expected = old_registry.loc[old_registry.dataset_id=='proxy2000_v2_full','sha256'].iloc[0]
    assert sha(old).upper() == expected.upper()
    dest.mkdir(parents=True,exist_ok=False); archive.mkdir(parents=True,exist_ok=False)
    shutil.copy2(SOURCE,dest/'source.xlsx')
    shutil.copy2(registry_path,archive/'registry_before.csv')
    manifest=[]
    for name in ['proxy2000_v2','candidates']:
        source=ROOT/'data'/name
        if source.exists():
            for p in sorted(source.rglob('*')):
                if p.is_file():
                    manifest.append({'old_path':p.relative_to(ROOT).as_posix(),
                                     'archive_path':(archive/name/p.relative_to(source)).relative_to(ROOT).as_posix(),
                                     'bytes':p.stat().st_size,'sha256':sha(p)})
            shutil.move(str(source),str(archive/name))
    for row in manifest:
        assert sha(ROOT/row['archive_path']) == row['sha256']
    (archive/'manifest.json').write_text(json.dumps({'retired_at':datetime.now(timezone.utc).isoformat(),
        'reason':'User retired every earlier dataset; no historical performance transfers to the new scaffold',
        'files':manifest,'permanent_deletions':0},indent=2),encoding='utf-8')
    for i,r in old_registry.iterrows():
        if str(r.source_path).startswith('data/proxy2000_v2/'):
            old_registry.loc[i,'source_path']=str(r.source_path).replace('data/proxy2000_v2/','data/archive/retired_20261021/proxy2000_v2/')
            old_registry.loc[i,'status']='retired_20261021'
        if r.dataset_id!='gbsa_per_frame': old_registry.loc[i,'notes']='RETIRED: history only; invalid for current dataset. '+str(r.notes)
    out.to_csv(dest/'dataset.csv',index=False,lineterminator='\n')
    positions=[i+1 for i in range(int(seq.str.len().iloc[0])) if seq.str[i].nunique()>1]
    metadata={'dataset_id':'fad_latest_20261021','source':str(SOURCE),'source_sha256':sha(SOURCE),
        'canonical_csv':'data/latest_20261021/dataset.csv','sha256':sha(dest/'dataset.csv'),
        'rows':len(out),'unique_sequences':seq.nunique(),'lengths':seq.str.len().value_counts().to_dict(),
        'variable_positions_1based':positions,'target':'gbsa','target_mapping':'MMGBSA -> gbsa',
        'dock_mapping':'Docking Score -> dock; availability-dependent auxiliary arm only',
        'old_sequence_overlap':0,'wt_sequence':None,'nupack_temperature_status':'awaiting user confirmation; existing 30 C default is explicitly provisional',
        'instructions_in_workbook':'none executed; workbook cells treated as data only'}
    (dest/'manifest.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    new={'dataset_id':'fad_latest_20261021','status':'canonical','role':'full_labeled_dataset','rows':len(out),
         'columns':len(out.columns),'sha256':metadata['sha256'].upper(),'source_path':metadata['canonical_csv'],
         'mfe_engine':'not_precomputed','notes':'Only active dataset; source.xlsx immutable; no old features reused'}
    pd.concat([old_registry,pd.DataFrame([new])],ignore_index=True).to_csv(registry_path,index=False,lineterminator='\n')
    (ROOT/'data/active_dataset.json').write_text(json.dumps({'dataset_id':new['dataset_id'],'path':new['source_path'],
        'sha256':new['sha256'],'manifest':'data/latest_20261021/manifest.json'},indent=2),encoding='utf-8')
    # Immutable historical run directories remain in place so their relative references survive.
    records=[]
    for name in ['runs','evidence','experiments']:
        d=ROOT/name
        for p in sorted(d.iterdir()) if d.exists() else []:
            records.append({'path':p.relative_to(ROOT).as_posix(),'status':'retired_for_current_dataset',
                            'reason':'Pre-refresh historical evidence; do not pool with new data experiments'})
    (archive/'historical_results_index.json').write_text(json.dumps(records,indent=2),encoding='utf-8')
    print(json.dumps(metadata,indent=2))
if __name__=='__main__': main()
