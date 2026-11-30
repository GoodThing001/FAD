from pathlib import Path
import json,psutil,time
ROOT=Path('/home/hzeng/project/FAD_REFRESH_20261021');TAG='tabpfn35_vs_tabicl_greedy_20261029';OUT=ROOT/'reports'/TAG
value={'time_unix':time.time()}
for name in ['archive_launch.json','archive_preparation_receipt.json','delivery_review/postprocess_complete.json']:
    if (OUT/name).exists():value[name]=json.loads((OUT/name).read_text())
pid=value.get('archive_launch.json',{}).get('PID');value['process_alive']=bool(pid and psutil.pid_exists(pid))
archive=Path('/tmp')/(TAG+'_delivery.tar.gz');value['archive_bytes_so_far']=archive.stat().st_size if archive.exists() else None
log=OUT/'archive_stdout.log'
if log.exists():value['log_tail']=log.read_text()[-4000:]
print(json.dumps(value))
