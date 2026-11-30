"""Additive deployment/launch only; original frozen deployment stays byte-identical."""
from pathlib import Path
import argparse,hashlib,json,posixpath,shlex,sys
from sync_remote import connect,run,_mkdirs
from refresh_remote_20261021 import REMOTE,PY,NP
ROOT=Path(__file__).resolve().parents[1]
REPORT='reports/reference_addition_20261021'
def main():
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['push','probe','launch','status']);a=ap.parse_args();c=connect()
    try:
        if a.mode=='push':
            paths=['scripts/reproduction/refresh_reference_features_20261021.py','scripts/reproduction/refresh_reference_benchmark_20261021.py','tools/refresh_reference_orchestrate_20261021.py','configs/experiments/refresh_reference_20261021','data/latest_20261021/reference.json','data/latest_20261021/FMN核糖开关突变信息.docx','data/latest_20261021/data.xlsx','data/latest_20261021/README.md','data/latest_20261021/source_document_manifest.json','docs/项目记录/参考序列补充特征冻结方案_20261021.md']
            s=c.open_sftp();manifest={}
            for raw in paths:
                p=ROOT/raw
                for f in sorted(p.rglob('*')) if p.is_dir() else [p]:
                    if not f.is_file():continue
                    rel=f.relative_to(ROOT).as_posix();remote=REMOTE+'/'+rel;h=hashlib.sha256(f.read_bytes()).hexdigest()
                    try:
                        with s.open(remote,'rb') as r:existing=hashlib.sha256(r.read()).hexdigest()
                        assert existing==h,f'Existing file differs; refusing overwrite: {rel}'
                    except FileNotFoundError:
                        _mkdirs(s,posixpath.dirname(remote));s.put(str(f),remote)
                    manifest[rel]=h
            folder=ROOT/REPORT;folder.mkdir(parents=True,exist_ok=True);file=folder/'deployed_manifest.json';file.write_text(json.dumps(manifest,indent=2));_mkdirs(s,REMOTE+'/'+REPORT)
            try:
                with s.open(REMOTE+'/'+REPORT+'/deployed_manifest.json','rb') as r:assert json.loads(r.read())==manifest
            except FileNotFoundError:s.put(str(file),REMOTE+'/'+REPORT+'/deployed_manifest.json')
            s.close()
            code=f"import json,pathlib,hashlib;root=pathlib.Path({REMOTE!r});m=json.loads((root/'deployed_source_manifest.json').read_text());assert all(hashlib.sha256((root/p).read_bytes()).hexdigest()==h for p,h in m.items());print('Original frozen deployment unchanged; supplement files added')"
            print(run(c,PY+' -c '+shlex.quote(code),timeout=30))
        elif a.mode=='probe':
            code="import sys,json,pathlib;sys.path.insert(0,'.');import pandas as pd,nupack;from scripts.reproduction.refresh_reference_features_20261021 import compute,partners;ref=json.loads(pathlib.Path('data/latest_20261021/reference.json').read_text());seq=ref['reference_sequence'];nupack.config.threads=1;m=nupack.Model(material='rna',celsius=30);z=nupack.mfe(strands=[seq],model=m)[0];st=str(z.structure);i,r=compute((0,seq,seq,ref['mutation_positions_1based'],st,partners(st),30,0.));assert len(r['checks'])==2;print(json.dumps({'n_features':len(r['features'])-1,'reference_probability':r['features']['ref_target_probability'],'checks':r['checks']}))"
            print(run(c,'cd '+shlex.quote(REMOTE)+' && '+NP+' -c '+shlex.quote(code),timeout=60))
        elif a.mode=='launch':
            argv=['nohup','nice','-n','15','env','PYTHONUNBUFFERED=1','OMP_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1','MKL_NUM_THREADS=1',PY,'tools/refresh_reference_orchestrate_20261021.py']
            code=f"import subprocess,pathlib,json,os;root=pathlib.Path({REMOTE!r});folder=root/{REPORT!r};assert not (folder/'driver.lock').exists();assert not (folder/'COMPLETE.json').exists();log=open(folder/'launcher.log','x');p=subprocess.Popen({argv!r},cwd=root,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True);print(json.dumps({{'pid':p.pid,'load':os.getloadavg(),'nupack_or_model_workers':2,'combined_active_training_worker_limit':7}}))"
            print(run(c,PY+' -c '+shlex.quote(code),timeout=20))
        else:
            code=f"import pathlib,json,time;root=pathlib.Path({REMOTE!r});report=root/{REPORT!r};out={{'complete':json.loads((report/'COMPLETE.json').read_text()) if (report/'COMPLETE.json').exists() else None,'failed':json.loads((report/'FAILED.json').read_text()) if (report/'FAILED.json').exists() else None,'runs':[]}}\nfor p in sorted((root/'runs').glob('refresh20261021_reference_*')):\n if not p.is_dir():continue\n f=p/'metrics.csv';ck=p/'checkpoints';out['runs'].append({{'id':p.name,'marker':next((m for m in ['DONE','FAILED'] if (p/m).exists()),'RUNNING'),'metric_rows':sum(1 for _ in f.open())-1 if f.exists() else 0,'checkpoint_jsons':len(list(ck.glob('row_*.json')))+len(list((ck/'cells').glob('*.json'))),'tail':(p/'stdout.log').read_text()[-500:] if (p/'stdout.log').exists() else ''}})\nprint(json.dumps(out,indent=2))"
            print(run(c,PY+' -c '+shlex.quote(code),timeout=20))
    finally:c.close()
if __name__=='__main__':main()
