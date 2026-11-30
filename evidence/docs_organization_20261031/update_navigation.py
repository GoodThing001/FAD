"""Update links from the preserved document text and final path mapping."""
from pathlib import Path
import csv
import os
import re
import zipfile
from urllib.parse import quote, unquote
from organize_docs import ROOT,DOCS,OUT,PAT

moves={ROOT/r['original_path']:ROOT/r['current_path'] for r in csv.DictReader(open(OUT/'path_changes.csv',encoding='utf-8-sig'))}
with zipfile.ZipFile(OUT/'original_texts.zip') as archive:
    for name in archive.namelist():
        old=ROOT/name
        current=moves.get(old,old)
        raw=archive.read(name)
        try:text=raw.decode('utf-8-sig')
        except UnicodeDecodeError:continue
        if old.suffix=='.md':
            def rewrite(match):
                token=match.group(1)
                value=token.strip().strip('<>')
                name,separator,anchor=value.partition('#')
                decoded=unquote(name)
                if not decoded or re.match(r'^[a-zA-Z]+://|^mailto:',decoded):return match.group(0)
                absolute=(old.parent/decoded).resolve()
                target=moves.get(absolute,absolute)
                if not target.exists() or target.drive.lower()!=current.drive.lower():return match.group(0)
                if current.parent==old.parent and target==absolute:return match.group(0)
                relative=Path(os.path.relpath(target,current.parent)).as_posix()
                if '%' in name:relative=quote(relative,safe='/.:_-')
                if separator:relative+='#'+anchor
                replacement='<'+relative+'>' if token.startswith('<') or ' ' in relative else relative
                start=match.start(1)-match.start()
                end=match.end(1)-match.start()
                return match.group(0)[:start]+replacement+match.group(0)[end:]
            text=PAT.sub(rewrite,text)
        for source,target in sorted(moves.items(),key=lambda kv:len(str(kv[0])),reverse=True):
            old_rel=source.relative_to(ROOT).as_posix()
            new_rel=target.relative_to(ROOT).as_posix()
            text=re.sub(r'(?<![\w/\\.\-])'+re.escape(old_rel),lambda m:new_rel,text)
            text=re.sub(r'(?<![\w/\\.\-])'+re.escape(old_rel.replace('/','\\')),lambda m:new_rel.replace('/','\\'),text)
            if old.suffix=='.csv':
                text=text.replace(source.relative_to(DOCS).as_posix(),target.relative_to(DOCS).as_posix())
        updated=(b'\xef\xbb\xbf' if raw.startswith(b'\xef\xbb\xbf') else b'')+text.encode('utf-8')
        if current.read_bytes()!=updated:current.write_bytes(updated)
print('Document navigation updated')
