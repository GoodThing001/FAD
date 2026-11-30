import subprocess,json,os
from pathlib import Path
root=Path('/home/hzeng/project/FAD_REFRESH_20261021');py='/home/hzeng/envs/tabpfn35_native_20261028/bin/python'
r=subprocess.run([py,'-B','-m','scripts.reproduction.tabpfn35_native_recovery1_20261028.diagnose_cpu'],cwd=root,env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'),capture_output=True,text=True);print(r.stdout);print(r.stderr);assert r.returncode==0
print((root/'reports/tabpfn35_native_recovery1_20261028/CPU_diagnosis/complete.json').read_text())
