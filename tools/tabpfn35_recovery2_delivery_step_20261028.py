"""Measure saved-record delivery work separately from model action costs."""
from pathlib import Path
import json,runpy,sys,time
import psutil
ROOT=Path(__file__).resolve().parents[1]
NAMES={'recover':'recover_tabpfn35_recovery2_delivery_20261028.py','audit':'review_tabpfn35_recovery2_saved_records_20261028.py','tables':'tabpfn35_recovery2_delivery_tables_20261028.py','report':'render_tabpfn35_recovery2_report_20261028.py'}
name=sys.argv[1];script=ROOT/'tools'/NAMES[name]
dest=ROOT/'reports/tabpfn35_native_recovery2_20261028/delivery_review';dest.mkdir(exist_ok=True)
receipt=dest/('local_'+name+'_process_cost.json');assert not receipt.exists()
start=time.time();wall=time.perf_counter();cpu=time.process_time();status='FAILED'
try:
    runpy.run_path(str(script),run_name='__main__');status='PASS'
finally:
    info=psutil.Process().memory_info()
    value={'status':status,'started_unix':start,'finished_unix':time.time(),'wall_seconds':time.perf_counter()-wall,'CPU_seconds':time.process_time()-cpu,'process_peak_RSS_GiB':getattr(info,'peak_wset',info.rss)/2**30,'scope':'saved-record script body after Python and measurement imports; no model loading, fit or predict','new_model_calls':0}
    receipt.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');print(json.dumps(value))
