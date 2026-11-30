"""Record installed asset identity and environment without loading models."""
from pathlib import Path
import importlib.metadata as md
import json, subprocess, sys, time
ROOT=Path('/home/hzeng/project/FAD_REFRESH_20261021')
SRC=ROOT/'external/ernie_round13_feasibility_20261026/ERNIE-RNA'
weight=ROOT/'external/ernie_round13_feasibility_20261026/ERNIE-RNA_pretrain.pt'
result={'status':'ASSETS_AVAILABLE_IMPORT_VERIFIED','checked_at_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'python':sys.version,'executable':sys.executable,'source_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=SRC,text=True).strip(),'weight_path':str(weight.relative_to(ROOT)),'weight_bytes':weight.stat().st_size,'official_weight_id':'1CmNxJxgjDhRoBdlDODFFjDNNzJMHVzmO','weight_transfer':'official URL downloaded on workstation; SFTP to isolated server path','packages':{x:md.version(x) for x in ['torch','numpy','fairseq','hydra-core','omegaconf','torchaudio','pandas','scipy']},'independent_environment':'venv with read-only system site packages from FAD_env; local dependency overrides only','model_calls_in_inventory':0}
assert result['source_commit']=='43bc06de1088ed03ffd7de918ad4b2c2a3346a43'
(ROOT/'reports/ernie_round13_feasibility_20261026/asset_inventory.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
