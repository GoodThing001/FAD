from pathlib import Path
import json,time,psutil
root=Path('/home/hzeng/project/FAD_REFRESH_20261021');out=root/'reports/tabpfn35_native_recovery2_20261028'
audits=list((out/'actions').glob('*/independent_array_audit.json'))
process=[]
archives=[]
for p in psutil.process_iter(['pid','cmdline','cpu_times','memory_info']):
    args=p.info['cmdline'] or []
    if args and Path(args[0]).name in ['tar','gzip']:
        archives.append({'PID':p.pid,'command':args,'CPU_seconds':sum(p.info['cpu_times'][:2])})
    if any('scripts/run_experiment.py'==a or 'scripts.reproduction.tabpfn35_native_recovery2_20261028.driver'==a for a in args):
        if any('tabpfn35_native_recovery2_20261028' in a for a in args):
            process.append({'PID':p.pid,'CPU_seconds':sum(p.info['cpu_times'][:2]),'RSS_GiB':p.info['memory_info'].rss/2**30})
            for child in p.children(recursive=True):
                process.append({'PID':child.pid,'parent':p.pid,'CPU_seconds':sum(child.cpu_times()[:2]),'RSS_GiB':child.memory_info().rss/2**30})
result={'time_unix':time.time(),'saved_action_audits':len(audits),'last_audits':sorted([{'id':p.parent.name,'mtime':p.stat().st_mtime} for p in audits],key=lambda r:r['mtime'])[-2:],'processes':process,'report_file_bytes':sum(p.stat().st_size for p in out.rglob('*') if p.is_file()),'run_markers':[n for n in ['DONE','FAILED'] if (root/'runs/tabpfn35_native_recovery2_20261028_execution'/n).exists()]}
archive=Path('/tmp/tabpfn35_native_recovery2_20261028_delivery.tar.gz')
if archive.exists():result['archive']={'bytes':archive.stat().st_size,'mtime':archive.stat().st_mtime}
result['archive_processes']=archives
for n in ['independent_array_audit.json','audit_FAILED.json','stage_decision.json','cost_totals.json']:
    if (out/n).exists():result[n]=json.loads((out/n).read_text())
for n in ['summary_metrics.csv','paired_comparisons.csv']:
    if (out/n).exists():result[n]=(out/n).read_text()
print(json.dumps(result))
