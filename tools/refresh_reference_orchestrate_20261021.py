"""Standalone new-reference supplement; original running files never overwritten."""
from __future__ import annotations
import hashlib,json,os,subprocess
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
PY='/home/hzeng/envs/FAD_env/bin/python';NP='/home/hzeng/envs/nupack_env_py39/bin/python'
REPORT=ROOT/'reports/reference_addition_20261021'
def run_stage(stage,python=PY):
    rid='refresh20261021_reference_'+stage;folder=ROOT/'runs'/rid
    if (folder/'DONE').exists():return folder
    if folder.exists():raise RuntimeError(f'Incomplete run retained: {rid}; inspect before recovery')
    with (ROOT/'runs'/(rid+'_launcher.log')).open('x') as log:
        proc=subprocess.Popen(['nohup','nice','-n','15',python,'scripts/run_experiment.py',f'configs/experiments/refresh_reference_20261021/{stage}.json','--run-id',rid],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True)
        rc=proc.wait()
    if rc or not (folder/'DONE').exists():raise RuntimeError(f'{rid} failed with rc {rc}')
    return folder
def interval(x):
    rng=np.random.default_rng(21021);x=np.asarray(x);b=rng.choice(x,(10000,len(x)),replace=True).mean(axis=1)
    return np.quantile(b,[.025,.975]).tolist()
def select_confirmation(dev):
    rows=[]
    for (model,features),g in dev.groupby(['model','features']):
        base='PKWEN' if features.startswith('PKWEN') else 'PKWE'
        baseline=dev[(dev.model==model)&(dev.features==base)].set_index('seed').spearman
        d=g.set_index('seed').spearman-baseline;assert len(d)==30 and d.notna().all();bounds=interval(d)
        rows.append({'model':model,'features':features,'base':base,'mean_delta':float(d.mean()),'ci95':bounds,'wins':int((d>1e-12).sum()),'ties':int((abs(d)<=1e-12).sum()),'losses':int((d< -1e-12).sum()),'eligible':bool(features!=base and d.mean()>=.005 and bounds[0]>0 and (d>1e-12).mean()>=.6)})
    (REPORT/'development_paired.json').write_text(json.dumps(rows,indent=2))
    eligible=sorted([r for r in rows if r['eligible']],key=lambda r:(-r['mean_delta'],r['model'],r['features']))[:3]
    recipes=[]
    for r in eligible:
        for key in [r['features'],r['base']]:
            recipe={'model':r['model'],'features':key,'selector':'all','target':'raw'}
            if recipe not in recipes:recipes.append(recipe)
    (REPORT/'frozen_recipes.json').write_text(json.dumps({'recipes':recipes,'eligible_development_rows':eligible,'rule':'mean paired delta>=.005,bootstrap CI low>0,win fraction>=.6; top3; same-base paired baselines'},indent=2))
    if recipes:
        config=json.loads((ROOT/'configs/experiments/refresh_reference_20261021/development.json').read_text());config['name']='reference_confirmation';config['arguments'].update({'recipes':'reports/reference_addition_20261021/frozen_recipes.json','seeds':100,'seed-start':22001});config['acceptance']['expected_rows']=100*len(recipes)
        (ROOT/'configs/experiments/refresh_reference_20261021/confirmation.json').write_text(json.dumps(config,indent=2))
    return recipes
def main():
    REPORT.mkdir(parents=True,exist_ok=True);lock=REPORT/'driver.lock'
    with lock.open('x') as f:f.write(str(os.getpid()))
    try:
        for p,h in json.loads((REPORT/'deployed_manifest.json').read_text()).items():assert hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h,p
        features=run_stage('features',NP);dev=run_stage('development');df=pd.read_csv(dev/'metrics.csv');assert len(df)==1440
        recipes=select_confirmation(df);confirm=run_stage('confirmation') if recipes else None
        result={'status':'DONE','feature_run':features.relative_to(ROOT).as_posix(),'development_run':dev.relative_to(ROOT).as_posix(),'development_rows':len(df),'confirmation_run':confirm.relative_to(ROOT).as_posix() if confirm else None,'confirmation_rows':100*len(recipes),'scope':'Supplement based on newly supplied149nt original reference; not part of original31-combination frozen suite;30C provisional','independent_prediction_audit':'pending final combined report'}
        (REPORT/'COMPLETE.json').write_text(json.dumps(result,indent=2))
    except Exception as e:
        (REPORT/'FAILED.json').write_text(json.dumps({'error':str(e)},indent=2));raise
    finally:lock.unlink(missing_ok=True)
if __name__=='__main__':main()
