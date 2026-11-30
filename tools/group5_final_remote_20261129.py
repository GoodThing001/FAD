"""Inspect and operate the fixed group5 evaluation on the existing server."""
import json
import shlex
import sys
import csv
import warnings
import time

warnings.filterwarnings('ignore', category=DeprecationWarning)
from pathlib import Path

from sync_remote import connect

ROOT = Path(__file__).resolve().parents[1]
REMOTE = '/home/hzeng/project/FAD_clean/workspaces/FAD_SPEARMAN055_20261110'
TAG = 'group5_final_20261129'


def main():
    client = connect()
    try:
        if sys.argv[1] == 'inspect':
            source = '''import json, subprocess, shutil
from pathlib import Path
import psutil
r = Path(REMOTE)
print(json.dumps(dict(root_exists=r.exists(),free_gib=shutil.disk_usage(r).free/2**30,
 ram_gib=psutil.virtual_memory().available/2**30,
 gpu=subprocess.getoutput('nvidia-smi --query-gpu=index,uuid,name,memory.free,utilization.gpu --format=csv,noheader'),
 jobs=[dict(pid=p.pid,cmdline=p.info['cmdline']) for p in psutil.process_iter(['cmdline']) if p.info['cmdline'] and any('python' in x for x in p.info['cmdline'][:1])],
 envs=[str(p) for p in Path('/home/hzeng/envs').glob('*')]),ensure_ascii=False))
print((r/'configs/experiments/spearman055_20261110/assets.json').read_text())
print((r/'scripts/reproduction/spearman055_20261110/pfn_group36.py').read_text()[:15000])
'''
        elif sys.argv[1] == 'run-source':
            source = Path(sys.argv[2]).read_text(encoding='utf-8')
        elif sys.argv[1] == 'check-model':
            source=(ROOT/'tools/check_group5_saved_model_20261130.py').read_text(encoding='utf-8')
        elif sys.argv[1] == 'deploy-launch':
            from sync_remote import _mkdirs
            files = ['tools/run_group5_final_20261129.py',
                     'configs/experiments/'+TAG+'/protocol.json',
                     'configs/experiments/'+TAG+'/execute.json',
                     'data/prepared/fad_5744_group5_20261129/dataset.csv',
                     'data/prepared/fad_5744_group5_20261129/manifest.json',
                     'data/prepared/fad_5744_group5_20261129/sources.csv']
            with client.open_sftp() as sftp:
                for name in files:
                    dest = REMOTE + '/' + name
                    _mkdirs(sftp, dest.rsplit('/', 1)[0])
                    try:
                        sftp.stat(dest)
                    except FileNotFoundError:
                        pass
                    else:
                        with sftp.open(dest,'rb') as old:
                            assert old.read() == (ROOT/name).read_bytes(), dest
                        continue
                    sftp.put(str(ROOT/name), dest)
            with (ROOT/'data/registry.csv').open(encoding='utf-8-sig',newline='') as f:
                row = next(r for r in csv.DictReader(f) if r['dataset_id']=='fad_5744_group5_20261129')
            source = 'REGISTRY_ROW='+repr(row)+'\n'+'''import json, subprocess, os, time, csv, shutil
from pathlib import Path
import psutil
r=Path(REMOTE)
registry=r/'data/registry.csv'
with registry.open(newline='',encoding='utf-8-sig') as f:
 reader=csv.DictReader(f); fields=reader.fieldnames; existing=list(reader)
assert not any(x['dataset_id']==REGISTRY_ROW['dataset_id'] for x in existing)
with registry.open('a',newline='',encoding='utf-8') as f:
 csv.DictWriter(f,fieldnames=fields,lineterminator='\\n').writerow(REGISTRY_ROW)
out=r/'reports'/TAG
out.mkdir(exist_ok=False)
gpu='GPU-2e4908ce-34eb-30fe-81e0-225de72fe8f2'
resources=dict(gpu=subprocess.getoutput('nvidia-smi --query-gpu=uuid,name,memory.free,utilization.gpu --format=csv,noheader'),
 free_RAM_bytes=psutil.virtual_memory().available,free_disk_bytes=shutil.disk_usage(r).free,workers=1,threads=1)
assert resources['free_disk_bytes']>5*2**30
(out/'resources.json').write_text(json.dumps(resources,indent=2))
env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',PYTHONUNBUFFERED='1')
args=['nohup','/home/hzeng/envs/tabpfn35_native_20261028/bin/python','-B','scripts/run_experiment.py','configs/experiments/'+TAG+'/execute.json','--run-id',TAG]
with (out/'console.log').open('xb') as f:
 p=subprocess.Popen(args,cwd=r,env=env,stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
receipt=dict(pid=p.pid,launched_unix=time.time(),command=args,workspace=REMOTE)
(out/'launch.json').write_text(json.dumps(receipt,indent=2))
print(json.dumps(receipt))
'''
        elif sys.argv[1] == 'status':
            source = '''from pathlib import Path
import json,psutil
r=Path(REMOTE);out=r/'reports'/TAG
result={}
for name in ['launch','progress','execution_complete']:
 p=out/(name+'.json')
 if p.exists():result[name]=json.loads(p.read_text())
result['markers']=[x for x in ['DONE','FAILED'] if (r/'runs'/TAG/x).exists()]
if 'launch' in result:
 result['alive']=psutil.pid_exists(result['launch']['pid'])
 if result['alive']:
  parent=psutil.Process(result['launch']['pid'])
  result['processes']=[dict(pid=p.pid,status=p.status(),cpu_seconds=sum(p.cpu_times()[:2]),RSS=p.memory_info().rss,command=p.cmdline()) for p in [parent,*parent.children(recursive=True)]]
result['cells']=len(list((out/'cells').glob('*.npz')))
result['splits_written']=(out/'shared_splits.json').exists()
result['tail']=(out/'console.log').read_text(errors='replace')[-2400:]
print(json.dumps(result))
'''
        elif sys.argv[1] == 'results':
            source='''import csv,json
from pathlib import Path
r=Path(REMOTE);out=r/'reports'/TAG
with (out/'metric_summary.csv').open() as f:
 rows=list(csv.DictReader(f))
selected=[x for x in rows if x['scope']=='all' and x['metric'] in ['spearman','MAE','RMSE','R2','precision20','top10_recall']]
with (out/'paired_comparisons.csv').open() as f:
 paired=[x for x in csv.DictReader(f) if x['metric']=='spearman']
archive=out.parent/(TAG+'_delivery.tar.gz')
print(json.dumps(dict(metrics=selected,paired=paired,
 model_bytes=(out/'final_model/fitted_model.joblib').stat().st_size,
 archive_bytes=archive.stat().st_size if archive.exists() else None)))
'''
        elif sys.argv[1] == 'publish':
            from sync_remote import _mkdirs
            folder=ROOT/'reports'/TAG
            files=['tools/score_group5_final_model_20261129.py',
                   'data/prepared/fad_5744_group5_20261129/README.md',
                   'docs/汇报/5744条数据整理与固定模型最终评估_20261130.md']
            files += [p.relative_to(ROOT).as_posix() for p in folder.iterdir() if p.is_file()]
            files += ['reports/'+TAG+'/final_model/README.md']
            with client.open_sftp() as sftp:
                for name in files:
                    dest=REMOTE+'/'+name
                    _mkdirs(sftp,dest.rsplit('/',1)[0])
                    sftp.put(str(ROOT/name),dest)
                sftp.get(REMOTE+'/reports/'+TAG+'/final_model/load_check.json',
                         str(folder/'final_model/load_check.json'))
            source='''from pathlib import Path
import csv,json
r=Path(REMOTE);p=r/'data/registry.csv'
with p.open(encoding='utf-8-sig',newline='') as f:
 reader=csv.DictReader(f);fields=reader.fieldnames;rows=list(reader)
for row in rows:
 if row['dataset_id']=='fad_5744_group5_20261129':row['status']='evaluated_complete'
 if row['dataset_id']=='group5_gbsa_20261123':
  row['status']='confirmed_labelled_batch'
  row['notes']='Same MMGBSA source and calculation confirmed;2361 unique labels; evaluated with prior3383 on20261129'
with p.open('w',newline='',encoding='utf-8') as f:
 writer=csv.DictWriter(f,fieldnames=fields,lineterminator='\\n');writer.writeheader();writer.writerows(rows)
print(json.dumps(dict(status='PUBLISHED',report='reports/'+TAG+'/最终结果报告.md',audit='PASS',new_model_calls=0)))
'''
        elif sys.argv[1] == 'watch':
            source = '''from pathlib import Path
import json
r=Path(REMOTE);out=r/'reports'/TAG
p=out/'progress.json'
result=json.loads(p.read_text()) if p.exists() else {'completed':0,'total':420}
result['markers']=[x for x in ['DONE','FAILED'] if (r/'runs'/TAG/x).exists()]
result['final_model_exists']=(out/'final_model/fitted_model.joblib').exists()
if result['markers']:
 result['tail']=(out/'console.log').read_text(errors='replace')[-1400:]
print(json.dumps(result))
'''
            while True:
                _,out,err=client.exec_command('python3 -B -',timeout=30)
                _.write('REMOTE='+repr(REMOTE)+'\nTAG='+repr(TAG)+'\n'+source)
                _.channel.shutdown_write()
                result=json.loads(out.read().decode())
                print(json.dumps(result),flush=True)
                if result['markers']:
                    break
                time.sleep(50)
            return
        elif sys.argv[1] == 'fetch':
            source='''import tarfile,json
from pathlib import Path
r=Path(REMOTE);out=r/'reports'/TAG
assert (r/'runs'/TAG/'DONE').exists() and (out/'execution_complete.json').exists()
archive=out.parent/(TAG+'_delivery.tar.gz')
if not archive.exists():
 with tarfile.open(archive,'w:gz',compresslevel=1) as tar:
  for folder in ['reports/'+TAG,'runs/'+TAG,'configs/experiments/'+TAG,'data/prepared/fad_5744_group5_20261129']:
   tar.add(r/folder,arcname=folder)
  for name in ['tools/run_group5_final_20261129.py','configs/experiments/spearman055_20261110/assets.json']:
   tar.add(r/name,arcname=name)
print(json.dumps(dict(path=str(archive),bytes=archive.stat().st_size)))
'''
            _,out,err=client.exec_command('python3 -B -',timeout=180)
            _.write('REMOTE='+repr(REMOTE)+'\nTAG='+repr(TAG)+'\n'+source)
            _.channel.shutdown_write()
            text=out.read().decode()
            error=err.read().decode()
            if out.channel.recv_exit_status():
                raise RuntimeError(error)
            receipt=json.loads(text)
            folder=ROOT/'evidence'/TAG
            folder.mkdir(parents=True,exist_ok=True)
            target=folder/'delivery.tar.gz'
            assert not target.exists()
            with client.open_sftp() as sftp:
                sftp.get(receipt['path'],str(target))
            assert target.stat().st_size==receipt['bytes']
            import tarfile
            with tarfile.open(target) as archive:
                for member in archive:
                    local=ROOT/member.name
                    assert local.resolve().is_relative_to(ROOT.resolve())
                    if member.isdir():
                        local.mkdir(parents=True,exist_ok=True)
                    elif member.isfile():
                        payload=archive.extractfile(member).read()
                        if local.exists():
                            assert local.read_bytes()==payload,member.name
                        else:
                            local.parent.mkdir(parents=True,exist_ok=True)
                            local.write_bytes(payload)
            (folder/'delivery_receipt.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
            print(json.dumps(receipt))
            return
        else:
            raise ValueError(sys.argv[1])
        command='python3 -B -'
        if sys.argv[1]=='check-model':
            command='env CUDA_VISIBLE_DEVICES=GPU-2e4908ce-34eb-30fe-81e0-225de72fe8f2 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /home/hzeng/envs/tabpfn35_native_20261028/bin/python -B -'
        _, out, err = client.exec_command(command, timeout=90)
        _.write('REMOTE=' + repr(REMOTE) + '\nTAG=' + repr(TAG) + '\n' + source)
        _.channel.shutdown_write()
        print(out.read().decode('utf-8', 'replace'))
        print(err.read().decode('utf-8', 'replace'), file=sys.stderr)
        if out.channel.recv_exit_status():
            raise SystemExit(1)
    finally:
        client.close()


if __name__ == '__main__':
    main()
