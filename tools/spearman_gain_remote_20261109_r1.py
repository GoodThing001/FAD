"""Deploy, inspect, and recover the registered one-worker 5090 experiment."""
import argparse
import json
from pathlib import Path
import shutil
import tarfile
import time

from rna_vns_ils_remote_20261102 import connect, python, PYTHON

ROOT=Path(__file__).resolve().parents[1]
TAG='spearman_gain_20261109_r1'
REMOTE='/home/hzeng/project/FAD_SPEARMAN_GAIN_20261109_R1'
GPU='GPU-2e4908ce-34eb-30fe-81e0-225de72fe8f2'
EVIDENCE=ROOT/'evidence'/TAG
CFG=ROOT/'configs/experiments'/TAG


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


def run(client,source,timeout=60):
    scope={'REMOTE':REMOTE,'TAG':TAG,'PYTHON':PYTHON,'GPU':GPU}
    return python(client,'\n'.join(k+'='+repr(v) for k,v in scope.items())+'\n'+source,timeout)


def deploy(client):
    plan=json.loads((CFG/'protocol.json').read_text(encoding='utf-8'))
    names=['scripts/run_experiment.py','data/registry.csv','data/active_dataset.json',
           'data/latest_20261021/reference.json',*plan['inputs'].values(),
           'scripts/reproduction/real_label_gain_20261109/__init__.py',
           'scripts/reproduction/real_label_gain_20261109/common.py',
           'scripts/reproduction/tabicl_round10_20261025/__init__.py',
           'scripts/reproduction/tabicl_round10_20261025/common.py',
           'scripts/reproduction/tabicl_round10_20261025/model.py',
           'scripts/reproduction/rnafm_round9_20261025/__init__.py',
           'scripts/reproduction/rnafm_round9_20261025/common.py',
           'configs/experiments/real_label_gain_20261109/source_identity.json']
    names += [p.relative_to(ROOT).as_posix() for p in (ROOT/'scripts/reproduction'/TAG).glob('*.py')]
    names += [p.relative_to(ROOT).as_posix() for p in CFG.iterdir() if p.is_file()]
    names += ['evidence/'+TAG+'/'+n for n in ('input_admission.json','historical_bridge_metrics.json','local_resources.json')]
    assert not any('/sealed_R/' in p or '/restricted_source/' in p for p in names)
    payload=EVIDENCE/'payload.tar.gz'
    with tarfile.open(payload,'x:gz',compresslevel=1) as ar:
        for name in sorted(set(names)):
            ar.add(ROOT/name,arcname=name,recursive=False)
        ar.add('C:/Users/mmc/.agents/skills/get-available-resources/scripts/detect_resources.py',
               arcname='tools/detect_resources.py',recursive=False)
    run(client,'from pathlib import Path\nPath(REMOTE).mkdir(exist_ok=False)\nprint("NEW_WORKSPACE")')
    with client.open_sftp() as s:
        s.put(str(payload),REMOTE+'/payload.tar.gz')
    rec=run(client,"""import tarfile,json
from pathlib import Path
r=Path(REMOTE)
with tarfile.open(r/'payload.tar.gz') as a:
 for m in a:
  assert m.isfile() and (r/m.name).resolve().is_relative_to(r)
  a.extract(m,r)
 count=len(a.getmembers())
print(json.dumps({'workspace':REMOTE,'R_truth_uploaded':False,'files':count}))
""",120)
    write(EVIDENCE/'deployment.json',json.loads(rec))
    print(rec)


def launch(client):
    rec=run(client,"""import os,subprocess,json,time,shutil
from pathlib import Path
import psutil
r=Path(REMOTE);out=r/'reports'/TAG;out.mkdir(parents=True,exist_ok=True)
assert not (out/'launch.json').exists() and not (r/'runs'/TAG).exists()
plan=json.loads((r/'configs/experiments'/TAG/'protocol.json').read_text())
assert time.time()<plan['deadline_unix']
gpu=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,name,memory.total,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True)
active=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_gpu_memory','--format=csv,noheader,nounits'],text=True)
selected=next(row.split(',') for row in gpu.splitlines() if row.startswith(GPU))
assert '5090' in selected[1] and int(selected[3])>=8192
assert shutil.disk_usage(r).free>=5*2**30
resource=dict(GPU=GPU,nvidia_smi=gpu,other_GPU_processes=active,logical_cpus=os.cpu_count(),load=os.getloadavg(),free_RAM_bytes=psutil.virtual_memory().available,free_disk_bytes=shutil.disk_usage(r).free,model_workers=1,BLAS_threads=1,nupack_workers=4)
(out/'resource_admission.json').write_text(json.dumps(resource,indent=2))
env=dict(os.environ,CUDA_VISIBLE_DEVICES=GPU,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
 MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',PYTHONUNBUFFERED='1')
args=['nohup',PYTHON,'-X','utf8','-B','scripts/run_experiment.py','configs/experiments/'+TAG+'/execute.json','--run-id',TAG]
with (out/'console.log').open('xb') as f:
 p=subprocess.Popen(args,cwd=r,env=env,stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
receipt={'pid':p.pid,'launch_unix':time.time(),'workspace':REMOTE,'GPU':GPU,'command':args}
(out/'launch.json').write_text(json.dumps(receipt,indent=2))
print(json.dumps(receipt))
""")
    write(EVIDENCE/'launch.json',json.loads(rec))
    print(rec)


def status(client):
    rec=run(client,"""from pathlib import Path
import json,time,psutil
r=Path(REMOTE);out=r/'reports'/TAG
result={'sample_unix':time.time()}
for name in ['launch','progress','active_process','call_ledger','bridge_decision','development_decision','confirmation_decision','execution_complete']:
 p=out/(name+'.json')
 if p.is_file():result[name]=json.loads(p.read_text())
result['markers']=[n for n in ('DONE','FAILED') if (r/'runs'/TAG/n).is_file()]
if 'launch' in result:
 try:
  p=psutil.Process(result['launch']['pid'])
  result['processes']=[{'pid':x.pid,'status':x.status(),'name':x.name(),'RSS':x.memory_info().rss} for x in [p,*p.children(recursive=True)]]
 except (psutil.NoSuchProcess,psutil.AccessDenied):pass
result['console_tail']=(out/'console.log').read_text(errors='replace')[-1800:] if (out/'console.log').is_file() else ''
for name in ['features','preflight_ICL','preflight_PFN','bridge_ICL','development_PFN']:
 p=out/'logs'/(name+'.log')
 if p.is_file():result[name+'_log_tail']=p.read_text(errors='replace')[-900:]
print(json.dumps(result))
""")
    write(EVIDENCE/'latest_status.json',json.loads(rec))
    print(rec)


def fetch(client):
    result=json.loads(run(client,"""from pathlib import Path
import json,tarfile
r=Path(REMOTE);out=r/'reports'/TAG
assert (out/'execution_complete.json').is_file()
assert any((r/'runs'/TAG/n).is_file() for n in ['DONE','FAILED'])
a=r/'delivery.tar.gz'
if not a.is_file():
 with tarfile.open(a,'x:gz',compresslevel=1) as t:
  for folder in ('reports','configs/experiments','runs','evidence'):
   for p in (r/folder/TAG).rglob('*'):
    if p.is_file() and '__pycache__' not in p.parts:t.add(p,arcname=p.relative_to(r).as_posix(),recursive=False)
print(json.dumps({'archive':str(a),'bytes':a.stat().st_size}))
""",300))
    target=EVIDENCE/'delivery.tar.gz'
    started=time.perf_counter()
    if not target.exists():
        with client.open_sftp() as s, s.open(result['archive'],'rb') as src, target.open('xb') as dst:
            for offset in range(0,result['bytes'],16*1024**2):
                end=min(result['bytes'],offset+16*1024**2)
                for block in src.readv([(i,min(1024**2,end-i)) for i in range(offset,end,1024**2)]):
                    dst.write(block)
    assert target.stat().st_size==result['bytes']
    recovered=EVIDENCE/'recovered'
    recovered.mkdir(exist_ok=False)
    with tarfile.open(target) as a:
        for m in a:
            assert m.isfile() and (recovered/m.name).resolve().is_relative_to(recovered.resolve())
            a.extract(m,recovered)
    count=0
    for src in recovered.rglob('*'):
        if src.is_file():
            dest=ROOT/src.relative_to(recovered)
            if dest.exists():
                if dest.read_bytes()!=src.read_bytes():
                    assert dest.name=='CPU_RULE_TESTS_PASS.json',dest
                continue
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(src,dest)
            count+=1
    write(EVIDENCE/'delivery_receipt.json',dict(result,files_copied=count,
          wall_seconds=time.perf_counter()-started,R_truth_included=False))
    print(json.dumps({'archive_bytes':result['bytes'],'files_copied':count}))


def main():
    a=argparse.ArgumentParser()
    a.add_argument('action',choices=('deploy','launch','status','fetch'))
    action=a.parse_args().action
    c=connect()
    try:
        globals()[action](c)
    finally:
        c.close()


if __name__=='__main__':
    main()
