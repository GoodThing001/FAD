"""Scoped deployment, single launch and complete artifact recovery."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import shlex
import sys
import tarfile
import time

ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/'tools'))
from sync_remote import connect,_mkdirs
TAG='one_shot_1000_design_v1_20261030';REMOTE='/home/hzeng/project/FAD_ONE_SHOT_1000_V1_20261030'
IDENTITY='/home/hzeng/project/FAD_REFRESH_20261021';PY='/home/hzeng/envs/tabicl_round15_feasibility_20261026/bin/python'
OUT=ROOT/'reports'/TAG;EVIDENCE=ROOT/'evidence'/TAG

def run(client,cmd,timeout=60):
    _,o,e=client.exec_command(cmd,timeout=timeout);out=o.read().decode('utf-8','replace');err=e.read().decode('utf-8','replace');rc=o.channel.recv_exit_status()
    if rc:raise RuntimeError(f'remote exit {rc}: {out}\n{err}')
    return out

def python(client,source):
    encoded=base64.b64encode(source.encode()).decode()
    return run(client,PY+' -B -c '+shlex.quote("import base64;exec(base64.b64decode('"+encoded+"'))"))

def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['deploy','sync-prelaunch','cpu','launch','status','fetch']);a=p.parse_args();client=connect()
    try:
        if a.mode=='deploy':
            # Verify original-host data and ledger availability before copying inputs.
            code="""
import csv,json,hashlib
from pathlib import Path
r=Path(IDENTITY);new=Path(REMOTE);assert not new.exists(),'independent_workspace_already_exists'
reference=json.loads((r/'data/latest_20261021/reference.json').read_text())['reference_sequence'];pos=[115,116,117,118,119,133,134,135,136,137,138,139];submissions=[]
for path in (r/'runs').glob('**/ledger.csv'):
 for row in csv.DictReader(path.open(encoding='utf-8-sig')):
  s=row.get('sequence','')
  if len(s)==149 and set(s)<=set('ACGU') and all(s[i]==reference[i] for i in range(149) if i+1 not in pos):submissions.append({'path':str(path),'code':''.join(s[p-1] for p in pos)})
print(json.dumps({'data_sha256':hashlib.sha256((r/'data/latest_20261021/dataset.csv').read_bytes()).hexdigest(),'current_domain_submissions':submissions,'prior_runs':[str(p) for p in (r/'runs').glob('*one_shot*')]}))
""".replace('IDENTITY',repr(IDENTITY)).replace('REMOTE',repr(REMOTE))
            value=json.loads(python(client,code));assert not value['prior_runs']
            assert value['data_sha256'].upper()==json.loads((OUT/'prepared.json').read_text(encoding='utf-8'))['data_sha256']
            assert not value['current_domain_submissions'],'additional_registered_submissions_require_preparation_update_before_R_freeze'
            (EVIDENCE/'remote_prior_inventory.json').write_text(json.dumps(value,indent=2),encoding='utf-8')
            s=client.open_sftp();paths=[ROOT/'scripts/run_experiment.py',ROOT/'data/active_dataset.json',ROOT/'data/registry.csv',ROOT/'data/latest_20261021/dataset.csv',ROOT/'data/latest_20261021/reference.json',ROOT/'configs/experiments/tabpfn35_vs_tabicl_greedy_20261029/frozen_plan.json']
            for folder in [ROOT/'scripts/reproduction'/TAG,ROOT/'configs/experiments'/TAG,OUT,EVIDENCE]:paths.extend(x for x in folder.rglob('*') if x.is_file() and '__pycache__' not in x.parts and x.suffix!='.pyc')
            for local in paths:
                dest=REMOTE+'/'+local.relative_to(ROOT).as_posix();_mkdirs(s,dest.rsplit('/',1)[0]);s.put(str(local),dest)
            s.close()
            print(python(client,"from pathlib import Path; r=Path("+repr(REMOTE)+"); (r/'external').symlink_to("+repr(IDENTITY+'/external')+",target_is_directory=True); print('Independent workspace deployed; existing model assets reused read-only')"))
        elif a.mode=='sync-prelaunch':
            assert python(client,"from pathlib import Path; assert not (Path("+repr(REMOTE)+")/'reports'/"+repr(TAG)+"/'supervisor_started.json').exists(); print('prelaunch')").strip()=='prelaunch'
            s=client.open_sftp()
            for path in (ROOT/'scripts/reproduction'/TAG).glob('*.py'):s.put(str(path),REMOTE+'/'+path.relative_to(ROOT).as_posix())
            s.close();print('Final prelaunch source synchronized; no attempts made')
        elif a.mode=='cpu':
            cmd='cd '+shlex.quote(REMOTE)+' && OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 '+PY+' -B -m scripts.reproduction.'+TAG+'.cpu_tests'
            print(run(client,cmd,timeout=180))
            s=client.open_sftp();s.get(REMOTE+'/evidence/'+TAG+'/CPU_RULE_TESTS_PASS.json',str(EVIDENCE/'remote_CPU_RULE_TESTS_PASS.json'));s.close()
        elif a.mode=='launch':
            assert (EVIDENCE/'remote_CPU_RULE_TESTS_PASS.json').exists()
            cmd='cd '+shlex.quote(REMOTE)+' && test ! -e reports/'+TAG+'/supervisor_started.json && nohup env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 '+PY+' -B scripts/reproduction/'+TAG+'/supervisor.py > reports/'+TAG+'/supervisor_console.log 2>&1 < /dev/null &'
            # A shell launch returns after spawning the single bounded process tree.
            print(run(client,cmd));(EVIDENCE/'launch_receipt.json').write_text(json.dumps({'sent_unix':time.time(),'remote_workspace':REMOTE,'command':cmd},indent=2),encoding='utf-8')
        elif a.mode=='status':
            source="""
from pathlib import Path
import json,time
r=Path(REMOTE);o=r/'reports'/TAG;result={'sample_unix':time.time()}
for name in ['execution_resource_manifest.json','supervisor_started.json','runner_launch.json','model_process_started.json','progress.json','call_ledger.json','resource_progress.json','process_costs.json','FAILED.json','RESOURCE_STOP.json','READY_FOR_REVIEW.json']:
 p=o/name;result[name]=json.loads(p.read_text()) if p.exists() else None
for name in ['supervisor_console.log','runner_console.log']:
 p=o/name;result[name]=p.read_text()[-4000:] if p.exists() else None
print(json.dumps(result))
""".replace('REMOTE',repr(REMOTE)).replace('TAG',repr(TAG))
            print(python(client,source))
        else:
            source="""
from pathlib import Path
import json,tarfile,time
r=Path(REMOTE);o=r/'reports'/TAG;assert (o/'process_costs.json').exists(),'process_tree_still_running'
archive=r/(TAG+'_delivery.tar.gz');assert not archive.exists()
groups=['reports/'+TAG,'evidence/'+TAG,'configs/experiments/'+TAG,'scripts/reproduction/'+TAG,'runs/'+TAG]
files=[p for group in groups for p in (r/group).rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc']
inventory=[{'path':p.relative_to(r).as_posix(),'bytes':p.stat().st_size} for p in files]
with tarfile.open(archive,'w:gz',compresslevel=1) as tar:
 for p in files:tar.add(p,arcname=p.relative_to(r).as_posix(),recursive=False)
print(json.dumps({'archive':str(archive),'archive_bytes':archive.stat().st_size,'files':inventory}))
""".replace('REMOTE',repr(REMOTE)).replace('TAG',repr(TAG))
            started=time.time();value=json.loads(python(client,source));s=client.open_sftp();dest=EVIDENCE/'delivery.tar.gz';assert not dest.exists();s.get(value['archive'],str(dest));s.close();assert dest.stat().st_size==value['archive_bytes']
            staging=EVIDENCE/'recovered';staging.mkdir(exist_ok=False)
            with tarfile.open(dest) as tar:
                for member in tar:
                    target=(staging/member.name).resolve();assert staging.resolve() in target.parents and member.isfile()
                    tar.extract(member,staging)
            for item in value['files']:assert (staging/item['path']).stat().st_size==item['bytes']
            value.update(transfer_and_extract_wall_seconds=time.time()-started,local_archive=str(dest),local_recovery=str(staging),model_calls_added=0)
            (EVIDENCE/'recovery_receipt.json').write_text(json.dumps(value,indent=2),encoding='utf-8');print(json.dumps({k:v for k,v in value.items() if k!='files'}))
    finally:client.close()

if __name__=='__main__':main()
