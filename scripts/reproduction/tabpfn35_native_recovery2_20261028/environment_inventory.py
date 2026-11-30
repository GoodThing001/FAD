from pathlib import Path
import sys,json,importlib.metadata as m,site
root=Path('/home/hzeng/project/FAD_REFRESH_20261021');tag='tabpfn35_native_recovery2_20261028'
names=['torch','numpy','pandas','scikit-learn','scipy','einops','huggingface-hub','safetensors','pydantic','pydantic-settings','joblib','tqdm','filelock','lightgbm','skrub','matplotlib','setuptools','tabpfn','typing_extensions']
versions={}
for name in names:
 try:versions[name]=m.version(name)
 except m.PackageNotFoundError:versions[name]=None
v={'executable':sys.executable,'prefix':sys.prefix,'base_prefix':sys.base_prefix,'sites':site.getsitepackages(),'packages':versions,'model_calls':0}
(root/'reports'/tag/'environment_base_inventory.json').write_text(json.dumps(v,indent=2)+'\n');print(json.dumps(v))
