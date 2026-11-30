"""One bounded, separately measured export and archive preparation process."""
from pathlib import Path
import json,time,os,subprocess,sys,resource
ROOT=Path('/home/hzeng/project/FAD_REFRESH_20261021');TAG='tabpfn35_vs_tabicl_greedy_20261029';OUT=ROOT/'reports'/TAG
assert (ROOT/'runs'/f'{TAG}_execution'/'DONE').exists() and json.loads((OUT/'runner_lifecycle.json').read_text())['return_code']==0
assert not (OUT/'archive_preparation_receipt.json').exists()
start=time.time();cpu_start=time.process_time();exec_code=Path(ROOT/'tools/tabpfn35_greedy_postprocess_20261029.py').read_text();exec(compile(exec_code,'saved_record_postprocess','exec'),{'__name__':'__main__'})
archive=Path('/tmp')/(TAG+'_delivery.tar.gz');assert not archive.exists();paths=['reports/'+TAG,'configs/experiments/'+TAG,'scripts/reproduction/'+TAG,'runs/'+TAG+'_execution','docs/汇报/TabPFN_C12与TabICL动态贪心同预算比较报告_20261029.md']
with archive.open('xb') as stream:
    tar=subprocess.Popen(['tar','-cf','-',*paths],cwd=ROOT,stdout=subprocess.PIPE);gzip=subprocess.Popen(['gzip','-1'],stdin=tar.stdout,stdout=stream);tar.stdout.close();_,ts,tu=os.wait4(tar.pid,0);_,gs,gu=os.wait4(gzip.pid,0);assert os.waitstatus_to_exitcode(ts)==os.waitstatus_to_exitcode(gs)==0
value={'status':'COMPLETE_ARCHIVE','started_unix':start,'finished_unix':time.time(),'full_postprocess_and_archive_wall_seconds':time.time()-start,'parent_self_CPU_seconds':time.process_time()-cpu_start,'parent_peak_RSS_GiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20,'tar_CPU_seconds':tu.ru_utime+tu.ru_stime,'gzip_CPU_seconds':gu.ru_utime+gu.ru_stime,'archive':str(archive),'archive_bytes':archive.stat().st_size,'tar_and_gzip_run_in_pipeline_not_additive_wall':True,'model_calls_added':0};(OUT/'archive_preparation_receipt.json').write_text(json.dumps(value,indent=2)+'\n');print(json.dumps(value))
