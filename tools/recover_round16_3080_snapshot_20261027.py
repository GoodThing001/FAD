"""One read-only observation and transactional recovery of existing column results."""
from pathlib import Path
from datetime import datetime, timezone, timedelta
import base64
import json
import sys
import tarfile
import time

from rna_round16_3080_remote_20261027 import connect, REMOTE

ROOT = Path(__file__).resolve().parents[1]
TAG = 'rna_round16_columns_3080_20261027'

REMOTE_CODE = r'''
from pathlib import Path
from datetime import datetime, timezone, timedelta
import base64,io,json,sqlite3,subprocess,sys,tarfile,time
import psutil
root=Path(ROOT_VALUE)
tag=TAG_VALUE
started=time.time()
def bjt(value):return datetime.fromtimestamp(value,timezone(timedelta(hours=8))).isoformat()
report=root/'reports'/tag
snapshot={'started_unix':started,'started_BJT':bjt(started),'remote_root':str(root),'run_id':tag+'_background_recording1',
 'new_model_calls':0,'remote_files_written':0,'observation':{},'processes':[],'sqlite_snapshots':[],'file_inventory':[]}
for name in ['worker0_progress.json','worker1_progress.json','resources.json','processes.json','FAILED.json','worker0_FAILED.json','worker1_FAILED.json','worker0_DONE.json','worker1_DONE.json','COMPLETE.json']:
 p=report/'background'/name
 snapshot['observation'][name]=json.loads(p.read_text(encoding='utf-8')) if p.exists() else None
for process in psutil.process_iter(['pid','name','cmdline','create_time']):
 try:
  command=' '.join(process.info['cmdline'] or [])
  if 'background_worker' in command or 'background_driver' in command:
   snapshot['processes'].append({'pid':process.pid,'name':process.name(),'command':command,'created_unix':process.create_time(),
    'RSS_bytes':process.memory_info().rss,'threads':process.num_threads(),'CPU_times':process.cpu_times()._asdict()})
 except (psutil.NoSuchProcess,psutil.AccessDenied):pass
snapshot['gpu_csv']=subprocess.check_output(['nvidia-smi','--query-gpu=index,name,utilization.gpu,memory.used,memory.total','--format=csv,noheader,nounits'],text=True).strip()
roots=[report,root/'configs/experiments'/tag,root/'scripts/reproduction'/tag,
 root/'scripts/reproduction/rna_round16_columns_3080_recording1_20261027',root/'runs'/(tag+'_background_recording1')]
extra=root/'reports/rna_feature_adaptation_round16_20261027'
for name in ['feature_catalog.csv','feature_catalog_canonical_generated.csv','groups.json','dataset_identity.json','canonical_array_checks.json',
 'canonical_width_scope.json','canonical_width_decision.json','feature_assembly.json','features_canonical.npz']:
 roots.append(extra/name)
roots.extend([root/'data/active_dataset.json',root/'data/registry.csv'])
files={}
for entry in roots:
 for p in ([entry] if entry.is_file() else entry.rglob('*')):
  if p.is_file() and '__pycache__' not in p.parts and not p.name.endswith(('.pyc','.tmp','-wal','-shm','-journal')):
   files[p.relative_to(root).as_posix()]=p
class AsciiTransport:
 def write(self,payload):
  sys.stdout.write(base64.b64encode(payload).decode('ascii')+'\n');sys.stdout.flush()
  return len(payload)
 def flush(self):sys.stdout.flush()
with tarfile.open(fileobj=AsciiTransport(),mode='w|gz') as archive:
 def add(name,payload):
  info=tarfile.TarInfo(name);info.size=len(payload);info.mtime=int(time.time());archive.addfile(info,io.BytesIO(payload))
 for relative,p in sorted(files.items()):
  before=time.time()
  if p.suffix=='.sqlite':
   source=sqlite3.connect(p.as_uri()+'?mode=ro',uri=True,timeout=5)
   memory=sqlite3.connect(':memory:')
   source.backup(memory);source.close()
   tables=[r[0] for r in memory.execute("SELECT name FROM sqlite_master WHERE type='table'")]
   counts=dict(memory.execute('SELECT state,count(*) FROM units GROUP BY state')) if 'units' in tables else None
   payload=('\n'.join(memory.iterdump())+'\n').encode('utf-8');memory.close()
   archived=relative[:-len('.sqlite')]+'.sql'
   snapshot['sqlite_snapshots'].append({'path':relative,'archive_path':archived,'started_BJT':bjt(before),'finished_BJT':bjt(time.time()),
    'states':counts,'bytes':len(payload),'method':'mode=ro source backup into memory; SQL dump of consistent memory database; no remote destination file'})
   relative=archived
  else:
   size=p.stat().st_size
   with p.open('rb') as handle:payload=handle.read(size)
  add(relative,payload)
  snapshot['file_inventory'].append({'path':relative,'bytes':len(payload),'read_started_BJT':bjt(before),'read_finished_BJT':bjt(time.time())})
 snapshot['finished_unix']=time.time();snapshot['finished_BJT']=bjt(snapshot['finished_unix'])
 snapshot['scope']='each SQLite is transactionally consistent; changing logs/status files have individual read timestamps, not one global atomic instant'
 add('snapshot_observation.json',json.dumps(snapshot,ensure_ascii=False,indent=2).encode('utf-8'))
'''


def main():
    now=datetime.now(timezone(timedelta(hours=8)))
    destination=ROOT/'evidence'/TAG/('recovery_snapshot_'+now.strftime('%Y%m%d_%H%M%S'))
    destination.mkdir(parents=True,exist_ok=False)
    receipt={'status':'RECOVERING','started_BJT':now.isoformat(),'destination':str(destination.relative_to(ROOT)),
             'new_model_calls':0,'remote_files_written':0,'one_time_observation':True}
    (destination/'recovery_receipt.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
    code=REMOTE_CODE.replace('ROOT_VALUE',repr(REMOTE)).replace('TAG_VALUE',repr(TAG))
    encoded=base64.b64encode(code.encode('utf-8')).decode('ascii')
    python=REMOTE+r'\.venv_tabicl\Scripts\python.exe'
    shell_code="[Console]::OutputEncoding=[System.Text.Encoding]::UTF8; & '"+python+"' -X utf8 -B -c \"import base64;exec(base64.b64decode('"+encoded+"'))\""
    shell_encoded=base64.b64encode(shell_code.encode('utf-16le')).decode('ascii')
    command='powershell -NoProfile -EncodedCommand '+shell_encoded
    client=connect();start=time.time();count=0
    archive=destination/'saved_records.tar.gz'
    try:
        _,stdout,stderr=client.exec_command(command,timeout=900)
        with archive.open('xb') as stream:
            while True:
                line=stdout.readline()
                if not line:break
                if not line.strip():continue
                block=base64.b64decode(line.strip(),validate=True)
                stream.write(block);count+=len(block)
        errors=stderr.read().decode('utf-8','replace');exit_code=stdout.channel.recv_exit_status()
        (destination/'transport_stderr.txt').write_text(errors,encoding='utf-8')
        receipt.update(transport_exit_code=exit_code,archive_bytes=count,elapsed_seconds=time.time()-start)
        assert exit_code==0,errors
        with tarfile.open(archive,'r:gz') as saved:saved.extractall(destination/'saved',filter='data')
        snapshot=json.loads((destination/'saved/snapshot_observation.json').read_text(encoding='utf-8'))
        import sqlite3
        for item in snapshot['sqlite_snapshots']:
            target=destination/'saved'/item['path']
            database=sqlite3.connect(target)
            database.executescript((destination/'saved'/item['archive_path']).read_text(encoding='utf-8'))
            database.close()
        receipt.update(status='COMPLETE_READ_ONLY_SNAPSHOT_RECOVERY',snapshot_started_BJT=snapshot['started_BJT'],
                       snapshot_finished_BJT=snapshot['finished_BJT'],files=len(snapshot['file_inventory']),
                       elapsed_seconds=time.time()-start)
    except BaseException as exc:
        receipt.update(status='RECOVERY_BLOCKED_OR_FAILED',error=repr(exc),elapsed_seconds=time.time()-start)
        raise
    finally:
        client.close();(destination/'recovery_receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
        print(json.dumps(receipt,ensure_ascii=True))


if __name__=='__main__':main()
