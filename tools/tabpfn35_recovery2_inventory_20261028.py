from pathlib import Path
import json,time
root=Path('/home/hzeng/project/FAD_REFRESH_20261021')
print(json.dumps({'time_unix':time.time(),'environment_candidates':{str(p):p.exists() for p in [Path('/home/hzeng/envs/tabpfn35_native_recovery1_20261028/bin/python'),Path('/home/hzeng/envs/tabpfn35_native_20261028/bin/python')]},'existing_validation_output':(root/'reports/tabpfn35_record_validation_20261028').exists(),'existing_recovery2_runs':[p.name for p in (root/'runs').glob('tabpfn35_native_recovery2_20261028*')],'old_GPU_ledger':json.loads((root/'reports/tabpfn35_native_recovery1_20261028/call_ledger.json').read_text()),'original_deadline_unix':1793177214.6371996+129600}))
