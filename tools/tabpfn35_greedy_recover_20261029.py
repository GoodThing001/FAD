"""Recover the complete archive and an explicitly scoped working projection."""
from pathlib import Path
import json,time,tarfile,shutil
ROOT=Path(__file__).resolve().parents[1];TAG='tabpfn35_vs_tabicl_greedy_20261029';DEST=ROOT/'evidence'/TAG/'delivery'
assert (DEST/'transfer_receipt.json').exists();archive=Path(json.loads((DEST/'transfer_receipt.json').read_text(encoding='utf-8'))['archive'])
start=time.time();cpu=time.process_time();entries=[];excluded=[];backups=DEST/'local_preparation_originals'
with tarfile.open(archive,'r|gz') as stream:
    for member in stream:
        if not member.isfile():continue
        parts=Path(member.name).parts;keep=True
        if len(parts)>3 and parts[:3]==('reports',TAG,'actions') and member.name.endswith('.npz'):
            keep=parts[-1] in ['request_inputs.npz','training_input.npz','validated_training_y.npz']
        if not keep:excluded.append({'entry':member.name,'bytes':member.size,'retained_in_full_archive':True});continue
        target=ROOT/member.name;assert target.resolve().is_relative_to(ROOT.resolve())
        data=stream.extractfile(member).read();target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists() and target.read_bytes()!=data:
            original=backups/member.name;original.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(target,original)
        target.write_bytes(data);entries.append({'entry':member.name,'bytes':len(data)})
value={'status':'COMPLETE_FULL_ARCHIVE_AND_SCOPED_EXTRACTION','archive':str(archive),'archive_bytes':archive.stat().st_size,'extracted_files':len(entries),'extracted_bytes':sum(x['bytes'] for x in entries),'full_distribution_and_state_NPZ_files_in_archive_only':excluded,'wall_seconds':time.time()-start,'CPU_seconds':time.process_time()-cpu,'model_calls_added':0}
(DEST/'extraction_receipt.json').write_text(json.dumps(value,indent=2)+'\n',encoding='utf-8');print(json.dumps({k:v for k,v in value.items() if not isinstance(v,list)}))
