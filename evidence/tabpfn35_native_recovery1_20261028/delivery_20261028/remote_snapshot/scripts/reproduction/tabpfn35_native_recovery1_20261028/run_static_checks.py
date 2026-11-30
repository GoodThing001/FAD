from pathlib import Path
import subprocess,os
root=Path('/home/hzeng/project/FAD_REFRESH_20261021')
subprocess.run(['/home/hzeng/envs/tabpfn35_native_recovery1_20261028/bin/python','-B','-m','scripts.reproduction.tabpfn35_native_recovery1_20261028.static_checks'],cwd=root,env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'),check=True)
