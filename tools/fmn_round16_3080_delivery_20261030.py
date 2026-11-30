"""Recover the completed 3080 subset over the existing SSH bridge; no models."""
from pathlib import Path
from datetime import datetime, timezone, timedelta
import argparse
import json
import shutil
import stat
import tarfile
import base64
import io
import zipfile
import time

from fmn_round16_3080_bridge_snapshot_20261030 import connection
from rna_round16_3080_remote_20261027 import SFTP_ROOT
from rna_round16_3080_recovery1_remote_20261028 import invoke

ROOT = Path(__file__).resolve().parents[1]
TAG = 'rna_round16_columns_3080_recovery1_20261028'
DELIVERY = ROOT / 'evidence' / TAG / 'delivery_20261030'
SAVED = DELIVERY / 'saved'
ARCHIVE = Path('C:/Users/mmc/.codex/visualizations/2026/10/21/01a15c07-d5f9-7d43-aadb-cb836c379edb/research_archives') / TAG / (TAG + '_delivery_20261030.tar.gz')
REPORT = 'docs/汇报/第十六轮3080逐数值列增量续跑结果_20261028.md'
TARGETS = ['reports/' + TAG, 'runs/' + TAG + '_background',
           'configs/experiments/' + TAG, 'scripts/reproduction/' + TAG,
           REPORT, 'reports/rna_feature_adaptation_round16_20261027/features_canonical.npz']


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def inventory(client):
    code = """from pathlib import Path
import json
root=Path('C:/Users/zh/project/FMN_R16_COLUMNS_20261027')
files=[]
for relative in TARGETS_VALUE:
 p=root/relative
 assert p.exists(),relative
 for f in ([p] if p.is_file() else sorted(p.rglob('*'))):
  if f.is_file() and '__pycache__' not in f.parts:
   info=f.stat();files.append(dict(path=f.relative_to(root).as_posix(),bytes=info.st_size,mtime_unix=info.st_mtime))
print(json.dumps(files,ensure_ascii=True))
""".replace('TARGETS_VALUE', repr(TARGETS))
    result=invoke(client, code)
    assert result['exit_code']==0, result['stderr']
    files=json.loads(result['stdout'])
    record = dict(beijing_time=datetime.now(timezone(timedelta(hours=8))).isoformat(),
                  remote_workspace=SFTP_ROOT, run=TAG + '_background',
                  files=files, total_bytes=sum(x['bytes'] for x in files),
                  file_count=len(files), new_model_calls=0)
    write(DELIVERY / 'remote_inventory.json', record)
    print(json.dumps({k: record[k] for k in ['file_count', 'total_bytes', 'new_model_calls']}), flush=True)


def pull(sftp, sqlite):
    source = json.loads((DELIVERY / 'remote_inventory.json').read_text(encoding='utf-8'))
    files = [x for x in source['files'] if x['path'].endswith('.sqlite') == sqlite]
    required = sum(x['bytes'] for x in files if not (SAVED / x['path']).exists())
    assert shutil.disk_usage(ROOT).free > required + 512 * 2**20, 'local_disk_space_for_recovery'
    start = time.perf_counter()
    cpu = time.process_time()
    recovered = []
    for item in files:
        target = SAVED / item['path']
        remote = SFTP_ROOT + '/' + item['path']
        if target.exists():
            assert target.stat().st_size == item['bytes'], 'existing_recovery_size_mismatch'
            copied = False
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            part = target.with_name(target.name + '.part')
            sftp.get(remote, str(part))
            assert part.stat().st_size == item['bytes'] == sftp.stat(remote).st_size
            part.replace(target)
            copied = True
        recovered.append(dict(**item, copied_now=copied))
        if sqlite or len(recovered) % 50 == 0:
            print(json.dumps(dict(recovered=len(recovered), total=len(files),
                                  last=item['path'], bytes=sum(x['bytes'] for x in recovered))), flush=True)
    record = dict(status='RECOVERED_SAVED_SQLITE' if sqlite else 'RECOVERED_METADATA',
                  files=recovered, bytes=sum(x['bytes'] for x in recovered),
                  wall_seconds=time.perf_counter()-start, CPU_seconds=time.process_time()-cpu,
                  new_model_calls=0, remote_mutations=0)
    write(DELIVERY / ('sqlite_recovery.json' if sqlite else 'metadata_recovery.json'), record)
    print(json.dumps({k:v for k,v in record.items() if k!='files'}), flush=True)


def archive(client):
    source=json.loads((DELIVERY/'remote_inventory.json').read_text(encoding='utf-8'))
    ARCHIVE.parent.mkdir(parents=True,exist_ok=True)
    assert not ARCHIVE.exists(), 'preserve_existing_archive'
    assert shutil.disk_usage(ARCHIVE.parent).free > source['total_bytes']+512*2**20
    command='tar.exe -czf - -C "C:\\Users\\zh\\project\\FMN_R16_COLUMNS_20261027" '+ ' '.join('"'+x+'"' for x in TARGETS)
    start=time.perf_counter();cpu=time.process_time();size=0;last=start
    _,stdout,stderr=client.exec_command(command,timeout=120)
    part=ARCHIVE.with_name(ARCHIVE.name+'.part')
    with part.open('xb') as stream:
        while True:
            block=stdout.read(2**20)
            if not block:break
            stream.write(block);size+=len(block)
            if time.perf_counter()-last>=20:
                last=time.perf_counter();print(json.dumps({'archive_bytes_received':size,'wall_seconds':last-start}),flush=True)
    error=stderr.read().decode('utf-8','replace');rc=stdout.channel.recv_exit_status()
    (DELIVERY/'archive_transport_stderr.txt').write_text(error,encoding='utf-8')
    assert rc==0,(rc,error)
    part.replace(ARCHIVE)
    write(DELIVERY/'archive_recovery.json',dict(status='ARCHIVE_STREAM_RECOVERED',archive=str(ARCHIVE),
          compressed_bytes=size,source_bytes=source['total_bytes'],source_files=source['file_count'],
          local_wall_seconds=time.perf_counter()-start,local_CPU_seconds=time.process_time()-cpu,
          archive_remote_CPU_seconds=None,archive_and_transfer_overlap=True,new_model_calls=0))
    print(json.dumps({'archive':str(ARCHIVE),'bytes':size}),flush=True)


def extract():
    source=json.loads((DELIVERY/'remote_inventory.json').read_text(encoding='utf-8'))
    expected={x['path']:x['bytes'] for x in source['files']};seen={}
    required=sum(size for name,size in expected.items() if not (SAVED/name).exists())
    assert shutil.disk_usage(ROOT).free > required+512*2**20
    start=time.perf_counter();cpu=time.process_time()
    with tarfile.open(ARCHIVE,'r|gz') as stream:
        for member in stream:
            if not member.isfile():continue
            name=member.name.replace('\\','/').removeprefix('./')
            assert name in expected and member.size==expected[name],name
            target=SAVED/name;target.parent.mkdir(parents=True,exist_ok=True)
            if target.exists():assert target.stat().st_size==member.size
            else:
                with stream.extractfile(member) as inp,target.open('xb') as out:shutil.copyfileobj(inp,out,2**20)
            seen[name]=target.stat().st_size
    assert seen==expected,'recovery_manifest_file_or_size_mismatch'
    record=dict(status='PASS_ALL_FILES_AND_SIZES_RECOVERED',files=len(seen),bytes=sum(seen.values()),
                archive=str(ARCHIVE),saved_root=str(SAVED),wall_seconds=time.perf_counter()-start,
                CPU_seconds=time.process_time()-cpu,new_model_calls=0)
    write(DELIVERY/'extraction_receipt.json',record);print(json.dumps(record),flush=True)


def small_records(client):
    source=json.loads((DELIVERY/'remote_inventory.json').read_text(encoding='utf-8'))
    selected=[x for x in source['files'] if x['path'].endswith(('.json','.py','.md')) or x['path'].endswith('/DONE') or x['path'].endswith('/paired_column_summary.csv')]
    code="""from pathlib import Path
import io,zipfile,base64
root=Path('C:/Users/zh/project/FMN_R16_COLUMNS_20261027');buffer=io.BytesIO();targets=TARGETS_VALUE
with zipfile.ZipFile(buffer,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as package:
 for item in targets:
  p=root/item
  for f in ([p] if p.is_file() else sorted(p.rglob('*'))):
   if f.is_file() and '__pycache__' not in f.parts and (f.suffix in ['.json','.py','.md'] or f.name in ['DONE','paired_column_summary.csv']):package.write(f,f.relative_to(root).as_posix())
print(base64.b64encode(buffer.getvalue()).decode('ascii'))
""".replace('TARGETS_VALUE',repr(TARGETS))
    start=time.perf_counter();result=invoke(client,code);assert result['exit_code']==0,result['stderr']
    data=base64.b64decode(result['stdout'].strip());archive_path=DELIVERY/'completion_and_summary_records.zip'
    archive_path.write_bytes(data)
    expected={x['path']:x['bytes'] for x in selected}
    with zipfile.ZipFile(io.BytesIO(data)) as package:
        assert set(package.namelist())==set(expected)
        for info in package.infolist():
            assert info.file_size==expected[info.filename]
            target=SAVED/info.filename;target.parent.mkdir(parents=True,exist_ok=True)
            content=package.read(info.filename)
            if target.exists():assert target.read_bytes()==content
            else:target.write_bytes(content)
    write(DELIVERY/'small_records_receipt.json',dict(status='COMPLETION_AND_SUMMARY_RECORDS_RECOVERED',
          files=len(selected),source_bytes=sum(expected.values()),zip_bytes=len(data),wall_seconds=time.perf_counter()-start,new_model_calls=0))
    print(json.dumps({'small_records_files':len(selected),'zip_bytes':len(data),'wall_seconds':time.perf_counter()-start}),flush=True)


def start_audit(client):
    sftp=client.open_sftp()
    try:
        for directory in ['evidence','evidence/'+TAG]:
            try:sftp.stat(SFTP_ROOT+'/'+directory)
            except FileNotFoundError:sftp.mkdir(SFTP_ROOT+'/'+directory)
        source=ROOT/'tools/review_fmn_round16_columns_delivery_20261030.py'
        sftp.put(str(source),SFTP_ROOT+'/evidence/'+TAG+'/'+source.name)
    finally:sftp.close()
    code="""from pathlib import Path
import subprocess,sys,json,time
root=Path('C:/Users/zh/project/FMN_R16_COLUMNS_20261027');base=root/'evidence'/TAG_VALUE;out=base/'independent_delivery_review_20261030'
assert not out.exists(),'independent_review_already_started'
out.mkdir();log=(out/'stdout.log').open('x',encoding='utf-8')
source=base/'review_fmn_round16_columns_delivery_20261030.py'
p=subprocess.Popen([sys.executable,'-X','utf8','-B',str(source),'--root',str(root),'--output',str(out)],cwd=root,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
record=dict(pid=p.pid,started_unix=time.time(),source=str(source.relative_to(root)),output=str(out.relative_to(root)),model_calls=0,CPU_threads=1)
(out/'launch.json').write_text(json.dumps(record,indent=2));print(json.dumps(record))
""".replace('TAG_VALUE',repr(TAG))
    result=invoke(client,code);assert result['exit_code']==0,result['stderr']
    record=json.loads(result['stdout']);write(DELIVERY/'independent_audit_launch.json',record);print(json.dumps(record),flush=True)


def audit_status(client, recover=False):
    if recover:
        code="""from pathlib import Path
import zipfile,io,base64
base=Path('C:/Users/zh/project/FMN_R16_COLUMNS_20261027/evidence')/TAG_VALUE
folder=base/'independent_delivery_review_r1_20261030'
if not folder.exists():folder=base/'independent_delivery_review_20261030'
assert (folder/'COMPLETE.json').exists() or (folder/'FAILED.json').exists()
buffer=io.BytesIO()
with zipfile.ZipFile(buffer,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as package:
 for f in sorted(folder.rglob('*')):
  if f.is_file() and f.name not in ['recomputed_per_seed_metrics.csv','recovered_physical_unit_costs.csv']:package.write(f,f.relative_to(folder).as_posix())
print(base64.b64encode(buffer.getvalue()).decode('ascii'))
"""
    else:
        code="""from pathlib import Path
import json,psutil
base=Path('C:/Users/zh/project/FMN_R16_COLUMNS_20261027/evidence')/TAG_VALUE
folder=base/'independent_delivery_review_r1_20261030'
if not folder.exists():folder=base/'independent_delivery_review_20261030'
launch_path=folder/'launch.json';launch=json.loads(launch_path.read_text()) if launch_path.exists() else {}
value=dict(launch=launch,output=str(folder),seeds_reviewed=len(list((folder/'seeds').glob('*.json'))),process_exists=psutil.pid_exists(launch['pid']) if launch else None)
log=folder/'stdout.log';value['stdout_tail']=log.read_text(encoding='utf-8',errors='replace')[-6000:] if log.exists() else None
value['actual_review_processes']=[]
for process in psutil.process_iter(['pid','cmdline']):
 try:
  command=process.info['cmdline'] or []
  if any('review_fmn_round16_columns_delivery_20261030.py' in x for x in command):value['actual_review_processes'].append(dict(pid=process.pid,command=command))
 except (psutil.NoSuchProcess,psutil.AccessDenied):pass
for name in ['COMPLETE.json','FAILED.json']:
 p=folder/name;value[name]=json.loads(p.read_text(encoding='utf-8')) if p.exists() else None
print(json.dumps(value,ensure_ascii=True))
"""
    result=invoke(client,code.replace('TAG_VALUE',repr(TAG)));assert result['exit_code']==0,result['stderr']
    if recover:
        data=base64.b64decode(result['stdout'].strip());path=DELIVERY/'independent_review_records.zip';path.write_bytes(data)
        out=DELIVERY/'independent_review';out.mkdir(exist_ok=True)
        with zipfile.ZipFile(io.BytesIO(data)) as package:
            for info in package.infolist():
                assert '..' not in Path(info.filename).parts and not Path(info.filename).is_absolute()
                target=out/info.filename;target.parent.mkdir(parents=True,exist_ok=True);content=package.read(info.filename)
                if target.exists():assert target.read_bytes()==content
                else:target.write_bytes(content)
        print(json.dumps({'independent_review_recovered':str(out),'zip_bytes':len(data)}),flush=True)
    else:
        value=json.loads(result['stdout']);write(DELIVERY/'independent_review_status.json',value)
        print(json.dumps({'seeds_reviewed':value['seeds_reviewed'],'process_exists':value['process_exists'],
                          'COMPLETE':value['COMPLETE.json'] is not None,'FAILED':value['FAILED.json'] is not None,'stdout_tail':value.get('stdout_tail'),'actual_review_processes':value.get('actual_review_processes')}),flush=True)


def run_audit(client):
    prior=json.loads((DELIVERY/'independent_review_status.json').read_text(encoding='utf-8'))
    assert prior['seeds_reviewed']==0 and not prior['process_exists'] and prior['COMPLETE.json'] is None and prior['FAILED.json'] is None and not prior.get('actual_review_processes')
    output='C:/Users/zh/project/FMN_R16_COLUMNS_20261027/evidence/'+TAG+'/independent_delivery_review_r1_20261030'
    start=time.perf_counter();cpu=time.process_time()
    record=dict(status='CPU_SAVED_RECORD_REVIEW_RUNNING',output=output,source='review_fmn_round16_columns_delivery_20261030.py',
                prior_entry_record=str(DELIVERY/'independent_review_status.json'),prior_entry_audited_seeds=0,prior_entry_CPU_seconds=None,new_model_calls=0)
    write(DELIVERY/'independent_audit_foreground_launch.json',record)
    command='C:/Users/zh/project/FMN_R16_COLUMNS_20261027/.venv_tabicl/Scripts/python.exe -X utf8 -B C:/Users/zh/project/FMN_R16_COLUMNS_20261027/evidence/'+TAG+'/review_fmn_round16_columns_delivery_20261030.py --root C:/Users/zh/project/FMN_R16_COLUMNS_20261027 --output '+output
    _,stdout,stderr=client.exec_command(command,timeout=120)
    with (DELIVERY/'independent_review_transport.log').open('x',encoding='utf-8') as log:
        for line in iter(stdout.readline,''):
            log.write(line);log.flush();print(line.rstrip(),flush=True)
    error=stderr.read().decode('utf-8','replace');rc=stdout.channel.recv_exit_status()
    (DELIVERY/'independent_review_transport_stderr.txt').write_text(error,encoding='utf-8')
    record.update(status='CPU_REVIEW_PROCESS_EXITED',return_code=rc,local_wall_seconds=time.perf_counter()-start,local_CPU_seconds=time.process_time()-cpu)
    write(DELIVERY/'independent_audit_foreground_exit.json',record)
    assert rc==0,error


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('mode', choices=['inventory', 'pull-metadata', 'pull-sqlite','pull-archive','extract','small-records','start-audit','audit-status','pull-audit','run-audit'])
    args=parser.parse_args()
    if args.mode=='extract':extract();return
    with connection() as client:
        if args.mode=='inventory': inventory(client)
        elif args.mode=='pull-archive':archive(client)
        elif args.mode=='small-records':small_records(client)
        elif args.mode=='start-audit':start_audit(client)
        elif args.mode in ['audit-status','pull-audit']:audit_status(client,args.mode=='pull-audit')
        elif args.mode=='run-audit':run_audit(client)
        else:
            sftp=client.open_sftp()
            try: pull(sftp, args.mode=='pull-sqlite')
            finally: sftp.close()


if __name__=='__main__': main()
