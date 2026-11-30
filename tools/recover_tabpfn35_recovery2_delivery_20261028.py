"""Recover the completed new package without duplicating large prediction arrays."""
from pathlib import Path
import tarfile,shutil,json
ROOT=Path(__file__).resolve().parents[1];TAG='tabpfn35_native_recovery2_20261028'

def main():
    base=ROOT/'evidence'/TAG/'delivery_20261028';archive=base/'remote_delivery.tar.gz';mirror=base/'remote_snapshot';originals=base/'preparation_local_originals';mirror.mkdir(exist_ok=False);originals.mkdir(exist_ok=False);counts={'files':0,'bytes':0,'report_files':0}
    with tarfile.open(archive) as tar:
        for member in tar:
            if not member.isfile():continue
            relative=Path(member.name)
            is_report=relative.parts[:2]==('reports',TAG)
            target=(ROOT/relative) if is_report else (mirror/relative);target.parent.mkdir(parents=True,exist_ok=True)
            if target.exists():
                backup=originals/relative;backup.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(target,backup)
            stream=tar.extractfile(member)
            with target.open('wb') as out:shutil.copyfileobj(stream,out)
            counts['files']+=1;counts['bytes']+=member.size;counts['report_files']+=int(is_report)
    # Machine contracts and run receipts reflect their actual server execution identity.
    for source in (mirror/'configs/experiments'/TAG).glob('*.json'):
        target=ROOT/'configs/experiments'/TAG/source.name
        if target.exists() and target.read_bytes()!=source.read_bytes():
            backup=originals/'configs/experiments'/TAG/source.name;backup.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(target,backup)
        shutil.copy2(source,target)
    shutil.copytree(mirror/'runs'/f'{TAG}_execution',ROOT/'runs'/f'{TAG}_execution')
    (base/'recovery_receipt.json').write_text(json.dumps({'status':'RECOVERED_TERMINAL_PACKAGE','archive':str(archive.relative_to(ROOT)),**counts,'large_report_arrays_not_duplicated_in_uncompressed_mirror':True},indent=2)+'\n',encoding='utf-8');print(counts)
if __name__=='__main__':main()
