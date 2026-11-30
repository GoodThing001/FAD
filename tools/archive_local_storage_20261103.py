"""Archive bulky experiment artifacts to both servers before local removal."""
from pathlib import Path
import argparse, base64, collections, concurrent.futures, hashlib, json, os
import shlex, shutil, tarfile, time, warnings, traceback

warnings.filterwarnings('ignore')
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'reports/local_storage_archive_20261103'
REMOTE = {'5090': '/home/hzeng/project/FAD_LOCAL_ARCHIVE_20261103',
          '3080': '/D:/FAD_LOCAL_ARCHIVE_20261103'}
WIN = r'D:\FAD_LOCAL_ARCHIVE_20261103'
BINARY = {'.npz','.npy','.ckpt','.pkl','.pickle','.joblib','.pt','.pth',
          '.safetensors','.sqlite','.db','.sql','.whl','.zip','.gz','.tgz','.tar'}
RAW_JSON = {'search_state.json','search_groups.json','events.json','state_before.json',
            'state_after.json','training_trace.json'}

def write(path, value):
    temporary=path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
    temporary.replace(path)

def plan():
    rows = json.loads((OUT/'inventory.json').read_text(encoding='utf-8'))
    selected=[]; groups=collections.defaultdict(list);resolved_files=set()
    for row in rows:
        p=Path(row['path']); parts=p.parts
        if parts[0] not in {'evidence','runs','reports','external'}: continue
        if 'local_storage_archive_20261103' in parts: continue
        # Keep live experiment and real label-return workspaces intact.
        if any(t in row['path'] for t in ['acquisition_gain_replay_20261103',
                 'one_shot_1000_label_return','one_shot_1000_v2_handoff']): continue
        if parts[0]=='runs' and len(parts)>1 and parts[1].startswith('one_shot_1000'): continue
        if p.suffix=='.part': continue
        if not (ROOT/p).resolve().is_relative_to(ROOT): continue
        name=p.name.lower()
        bulky = (p.suffix.lower() in BINARY or name.endswith(('.sqlite-wal','.sqlite-shm'))
                 or name in RAW_JSON or p.suffix=='.jsonl' and row['size']>1024**2 and 'ledger' not in name
                 or p.suffix=='.csv' and ('prediction' in name or row['size']>10*1024**2))
        if parts[0]=='external' and p.suffix.lower() not in {'.md','.json','.txt','.csv','.py','.yaml','.yml'}:
            bulky=True
        if p.suffix.lower()=='.csv' and any(t in name for t in ['metric','summary','paired','cost','audit','review','result']):
            bulky=False
        if bulky:
            resolved=(ROOT/p).resolve()
            if resolved in resolved_files:continue
            resolved_files.add(resolved)
            selected.append(row)
            groups['/'.join(parts[:2])].append(row)
    selected.sort(key=lambda x:x['path'])
    batches=[]; batch=[]; size=0
    for row in selected:
        if batch and (size+row['size']>1024**3 or len(batch)>=12000):
            batches.append(batch);batch=[];size=0
        batch.append(row);size+=row['size']
    if batch:batches.append(batch)
    result={'status':'PLANNED','local_root':str(ROOT),'remote_roots':REMOTE,
            'inventory_bytes':sum(x['size'] for x in rows),'selected_bytes':sum(x['size'] for x in selected),
            'selected_files':len(selected),'batches':len(batches),
            'groups':{k:{'bytes':sum(x['size'] for x in v),'files':len(v)} for k,v in groups.items()}}
    write(OUT/'plan.json',result)
    for i,b in enumerate(batches): write(OUT/f'batch_{i:03d}_files.json',b)
    # Result tables and run markers stay at their original paths.
    experiments=[]
    for top in ['evidence','reports','runs']:
        for directory in sorted((ROOT/top).iterdir()):
            if not directory.is_dir() or directory==OUT:continue
            markers=[p.name for p in directory.iterdir() if p.is_file() and
                     (p.name in {'DONE','FAILED','PARKED','NOT_COMPLETE'} or
                      any(t in p.name.lower() for t in ['decision','completion','summary','audit','review']))]
            tables=[p.relative_to(ROOT).as_posix() for p in directory.glob('*.csv')]
            experiments.append({'path':directory.relative_to(ROOT).as_posix(),
                                'records':markers,'retained_tables':tables})
    write(OUT/'experiment_result_index.json',experiments)
    print(json.dumps(result,ensure_ascii=False),flush=True)

def connect(host):
    if host=='5090':
        from sync_remote import connect as c
    else:
        from rna_round16_3080_remote_20261027 import connect as c
    return c()

def command(c,host,source):
    payload=base64.b64encode(source.encode()).decode()
    code="import base64;exec(base64.b64decode("+repr(payload)+"))"
    if host=='3080':
        from rna_round16_3080_remote_20261027 import powershell
        r=powershell(c,"& 'D:\\anaconda\\envs\\fad\\python.exe' -X utf8 -B -c \""+code.replace('"','\\"')+"\"")
        if r['exit_code']:raise RuntimeError(r['stderr'])
        return r['stdout']
    _,o,e=c.exec_command('python3 -B -c '+shlex.quote(code),timeout=300)
    out=o.read().decode();err=e.read().decode()
    if o.channel.recv_exit_status():raise RuntimeError(err)
    return out

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
    return h.hexdigest()

def unchanged(row):
    p=ROOT/row['path']
    resolved=p.resolve()
    if not resolved.is_relative_to(ROOT) or not p.is_relative_to(ROOT) or p.relative_to(ROOT).parts[0] not in {'runs','evidence','reports','external'}:
        raise ValueError(row['path'])
    s=p.stat()
    if (s.st_size,s.st_mtime_ns)!=(row['size'],row['mtime_ns']):raise RuntimeError('File changed: '+row['path'])
    return p

def upload(host,archive,manifest,sha):
    c=connect(host)
    try:
        directory=WIN if host=='3080' else REMOTE[host]
        command(c,host,'from pathlib import Path; import shutil; p=Path('+repr(directory)+'); p.mkdir(parents=True,exist_ok=True); assert shutil.disk_usage(p).free>'+str(archive.stat().st_size+2*1024**3))
        with c.open_sftp() as s:
            target=REMOTE[host]+'/'+archive.name
            try:s.stat(target);finished=True
            except FileNotFoundError:finished=False
            if not finished:
                try:offset=s.stat(target+'.part').st_size
                except FileNotFoundError:offset=0
                if offset>archive.stat().st_size:raise RuntimeError('Remote partial exceeds archive size')
                with archive.open('rb') as source,s.open(target+'.part','ab' if offset else 'wb') as dest:
                    source.seek(offset);dest.set_pipelined(True)
                    for block in iter(lambda:source.read(1024**2),b''):dest.write(block)
            s.put(str(manifest),REMOTE[host]+'/'+manifest.name)
        source="""from pathlib import Path
import hashlib,json
p=Path(DIRECTORY)/NAME
h=hashlib.sha256()
with p.open('rb') as f:
 for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
assert h.hexdigest()==SHA
if p.suffix=='.part':p=p.rename(p.with_suffix(''))
print(json.dumps({'sha256':h.hexdigest(),'bytes':p.stat().st_size}))
""".replace('DIRECTORY',repr(directory)).replace('NAME',repr(archive.name if finished else archive.name+'.part')).replace('SHA',repr(sha))
        receipt=json.loads(command(c,host,source));receipt['path']=REMOTE[host]+'/'+archive.name
        return receipt
    finally:c.close()

def progress(stage, batch=None, error=None):
    spec=json.loads((OUT/'plan.json').read_text(encoding='utf-8'))
    completed=[json.loads(p.read_text()) for p in OUT.glob('batch_*_receipt.json')]
    state={'status':stage,'batches_done':len(completed),'batches_total':spec['batches'],
           'files_deleted':sum(x['files'] for x in completed),
           'bytes_freed':sum(x['bytes_freed'] for x in completed),
           'disk_free':shutil.disk_usage(ROOT).free,'updated_unix':time.time(),
           'remote_roots':REMOTE,'pid':os.getpid(),'current_batch':batch}
    if error:state['error']=error
    write(OUT/'progress.json',state)
    return state

def delete_batch(i,rows,copies):
    if set(copies)!=set(REMOTE) or copies['5090']['sha256']!=copies['3080']['sha256'] or copies['5090']['bytes']!=copies['3080']['bytes']:
        raise RuntimeError('Both verified archive copies are required')
    log_path=OUT/f'batch_{i:03d}_deleted.jsonl'
    logged={}
    if log_path.exists():
        for line in log_path.read_text(encoding='utf-8').splitlines():
            entry=json.loads(line);logged[entry['path']]=entry['bytes']
    for row in rows:
        if row['path'] in logged:
            if (ROOT/row['path']).exists() or logged[row['path']]!=row['size']:
                raise RuntimeError('Deletion ledger differs from source: '+row['path'])
        else:unchanged(row)
    with log_path.open('a',encoding='utf-8') as log:
        for row in rows:
            if row['path'] in logged:continue
            unchanged(row).unlink()
            log.write(json.dumps({'path':row['path'],'bytes':row['size']},ensure_ascii=False)+'\n');log.flush()
    write(OUT/f'batch_{i:03d}_receipt.json',{'status':'ARCHIVED_BOTH_DELETED_LOCAL',
          'bytes_freed':sum(row['size'] for row in rows),'files':len(rows),
          'sha256':copies['5090']['sha256'],'copies':copies})

def sync_records():
    names=['README.md','plan.json','sizes.json','experiment_result_index.json',
           'deletion_authorization.json','retained_cost_tables.json','excluded_shared_runtime.json','path_aliases.json',
           'progress.json','completion.json','worker.json']
    paths=[OUT/n for n in names if (OUT/n).exists()]
    paths+=sorted(OUT.glob('batch_*_receipt.json'))
    paths+=sorted(OUT.glob('batch_*_verified.json'))
    for host in REMOTE:
        c=connect(host)
        try:
            with c.open_sftp() as s:
                for path in paths:s.put(str(path),REMOTE[host]+'/'+path.name)
        finally:c.close()

def execute(delete=True):
    spec=json.loads((OUT/'plan.json').read_text(encoding='utf-8'))
    authorization=json.loads((OUT/'deletion_authorization.json').read_text(encoding='utf-8'))
    assert authorization['authorized'] and authorization['approved_files']>=spec['selected_files']
    assert authorization['approved_bytes']>=spec['selected_bytes']
    write(OUT/'worker.json',{'pid':os.getpid(),'started_unix':time.time(),'command':'archive_local_storage_20261103.py resume'})
    progress('RUNNING')
    sync_records()
    for i in range(spec['batches']):
        receipt=OUT/f'batch_{i:03d}_receipt.json'
        verified=OUT/f'batch_{i:03d}_verified.json'
        if receipt.exists():continue
        manifest=OUT/f'batch_{i:03d}_files.json'
        rows=json.loads(manifest.read_text(encoding='utf-8'))
        archive=OUT/f'batch_{i:03d}.tar.gz'
        progress('RUNNING',i)
        if not verified.exists():
            archive_batch(i,rows,archive,manifest,verified)
        receipts=json.loads(verified.read_text())
        if delete:delete_batch(i,rows,receipts)
        if archive.exists():
            archive.unlink()
        print(json.dumps(progress('RUNNING',i)),flush=True)
    state=progress('COMPLETE' if delete else 'UPLOADED_BOTH')
    if delete:
        assert state['files_deleted']==spec['selected_files'] and state['bytes_freed']==spec['selected_bytes']
        for row in json.loads((OUT/'retained_cost_tables.json').read_text(encoding='utf-8')):unchanged(row)
        for path in ['data/active_dataset.json','data/latest_20261021/dataset.csv','data/registry.csv','scripts/run_experiment.py',
                     'reports/acquisition_gain_replay_20261103','experiment_result_index.json']:
            assert (OUT/path if path=='experiment_result_index.json' else ROOT/path).exists(),path
        write(OUT/'completion.json',state)
        readme=OUT/'README.md';text=readme.read_text(encoding='utf-8').split('\n## 归档结果\n')[0]
        readme.write_text(text+'\n## 归档结果\n\n已完成 '+str(state['batches_done'])+' 批，迁移并删除本地文件 '+str(state['files_deleted'])+' 个，释放 '+f"{state['bytes_freed']/2**30:.2f}"+' GiB。两端恢复位置及逐批索引见上文。\n',encoding='utf-8')
    sync_records();print(json.dumps(state),flush=True)

def archive_batch(i,rows,archive,manifest,verified):
        packed=OUT/f'batch_{i:03d}_packed.json'
        print(json.dumps({'batch':i,'stage':'packing','files':len(rows),'bytes':sum(x['size'] for x in rows)}),flush=True)
        if archive.exists() and not packed.exists():
            archive.rename(archive.with_name(archive.name+'.incomplete_'+str(time.time_ns())))
        if not archive.exists():
            with tarfile.open(archive,'x:gz',compresslevel=1) as tar:
                tar.add(manifest,arcname='_archive_index/'+manifest.name)
                for row in rows:
                    p=unchanged(row);tar.add(p,arcname=row['path'],recursive=False);unchanged(row)
            sha=digest(archive)
            write(packed,{'bytes':archive.stat().st_size,'sha256':sha})
        else:
            sha=digest(archive)
            assert sha==json.loads(packed.read_text())['sha256']
        print(json.dumps({'batch':i,'stage':'uploading','compressed_bytes':archive.stat().st_size}),flush=True)
        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            futures={h:pool.submit(upload_retry,h,archive,manifest,sha) for h in REMOTE}
            receipts={h:f.result() for h,f in futures.items()}
        write(verified,receipts)
        print(json.dumps({'batch':i,'stage':'verified_both'}),flush=True)

def upload_retry(host,archive,manifest,sha):
    import paramiko
    for attempt in range(3):
        try:return upload(host,archive,manifest,sha)
        except (OSError,EOFError,paramiko.SSHException):
            if attempt==2:raise
            time.sleep(10)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['plan','resume']);a=p.parse_args()
    try:
        if a.mode=='plan':plan()
        else:execute()
    except Exception as error:
        progress('STOPPED_UPLOAD_INCOMPLETE',error=type(error).__name__+': '+str(error))
        traceback.print_exc()
        raise SystemExit(1)
