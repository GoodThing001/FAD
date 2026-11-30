"""Organize reader-facing documents and retain original text in an evidence archive."""
from pathlib import Path
from collections import Counter
from urllib.parse import unquote, quote
import csv
import json
import os
import re
import zipfile

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / 'docs'
OUT = Path(__file__).resolve().parent
PAT = re.compile(r'\[[^\]]+\]\((<[^>]+>|(?:[^()]|\([^()]*\))+)\)')
PINNED = {
    '1000条候选测量交接与标签返回接口_20261031.md',
    '一次性1000条候选_协议绑定接口_20261031.md',
    '一次性1000条MMGBSA候选设计_冻结方案_20261030.md',
    'Codex执行端_一次性1000条MMGBSA候选生成_20261030.txt',
}
ROUNDS = ['第十六轮','第十五轮','第十四轮','第十三轮','第十二轮','第十一轮','第十轮',
          '第九轮','第八轮','第七轮','第六轮','第五轮','第四轮','第三轮','第二轮']


def record_category(name):
    if name in PINNED or name.startswith(('README','分类索引')):
        return None
    if '1000条' in name:
        return '01_1000条候选/研究依据'
    for round_name in ROUNDS:
        if round_name in name:
            return '03_各轮实验/' + round_name
    if any(term in name for term in ['新旧数据','新数据集重跑','参考序列','5090新增参考']):
        return '02_数据与参考'
    if any(term in name for term in ['并行','分流','分片','中断','TabPFN35经CPU','TabPFN35记录层']):
        return '04_执行与资源'
    if any(term in name for term in ['五臂','动态贪心','固定TabICL标签']):
        return '05_选样与标签量'
    if any(term in name for term in ['交接','指导对话','工作流决策']):
        return '06_交接与决策'
    if any(term in name for term in ['调研','研究建议','分阶段调研']):
        return '07_研究规划'
    if re.search(r'202609|2026100[1-6]',name) or name in ['迁移映射.md','清理优先级.md']:
        return '90_历史阶段/' + ('搜索与闭环' if any(x in name for x in ['搜索','遗传','七算法','阶段C','代理接口','模型卡','发布候选']) else '审计与维护')
    return '07_研究规划'


def report_category(name):
    if name.startswith(('README','分类索引')):
        return None
    for round_name in ROUNDS:
        if round_name in name:
            return '02_各轮实验/' + round_name
    if name.startswith('独立TabPFN35'):
        return '03_专项比较/TabPFN35原生回归'
    if any(x in name for x in ['五臂','有限池离线','动态贪心','固定TabICL标签']):
        return '03_专项比较/选样与标签量'
    if name.endswith('.zip'):
        return '05_分发包'
    if '20261024' in name:
        return '01_新数据基础结果'
    return '90_历史阶段/202610_阶段汇报'


def plan():
    moves = {}
    for folder, classifier in [('项目记录',record_category),('汇报',report_category)]:
        for source in sorted((DOCS/folder).iterdir()):
            if not source.is_file():
                continue
            category = classifier(source.name)
            if category:
                moves[source] = source.parent/category/source.name
    for source in sorted((DOCS/'论文改进').iterdir()):
        if not source.is_file() or source.name == 'README.md':
            continue
        name=source.name
        if name.startswith(('文献调研','优化空间','突破')): category='01_文献与方向'
        elif name.startswith(('候选闭环','策略对比','代码与运行')): category='03_闭环与选样'
        elif name.startswith(('A组','实验结果')): category='02_实验结果'
        else: category='04_方案与对接'
        moves[source]=source.parent/category/name
    for source in sorted((DOCS/'source_evidence').iterdir()):
        if not source.is_file() or source.name.startswith('分类索引'):continue
        category='02_验证与选择' if any(x in source.name for x in ['验证','重判','NUPACK']) else '01_特征定义'
        moves[source]=source.parent/category/source.name
    return moves


def destination(path,moves):
    return moves.get(path,path)


def main():
    assert not (OUT/'organization_result.json').exists(), 'Existing organization evidence must be retained'
    moves=plan()
    archive_path=OUT/'original_texts.zip'
    if archive_path.exists():
        with zipfile.ZipFile(archive_path) as archive:
            saved_text={ROOT/name:archive.read(name) for name in archive.namelist()}
        for old in saved_text:
            relative=old.relative_to(ROOT)
            if len(relative.parts)!=3 or relative.parts[0]!='docs':continue
            folder=relative.parts[1]
            if folder=='项目记录':category=record_category(old.name)
            elif folder=='汇报':category=report_category(old.name)
            elif folder=='论文改进':
                category=next((p.parent.relative_to(old.parent).as_posix() for p in (DOCS/folder).rglob(old.name) if p!=old),None)
            elif folder=='source_evidence':
                category=next((p.parent.relative_to(old.parent).as_posix() for p in (DOCS/folder).rglob(old.name) if p!=old),None)
            else:category=None
            if category:moves[old]=old.parent/category/old.name
        for current in (DOCS/'汇报').rglob('*'):
            if not current.is_file() or current.suffix not in ['.zip','.pptx']:continue
            old=DOCS/'汇报'/current.name
            category=report_category(old.name)
            if category and old.parent/category/old.name==current:moves[old]=current
    else:saved_text={}
    for old,new in moves.items():
        assert old.resolve().is_relative_to(DOCS.resolve())
        assert new.resolve().is_relative_to(DOCS.resolve())
        assert not (new.exists() and old.exists()), str(new)
    assert len(set(moves.values()))==len(moves)
    all_files=[p for p in DOCS.rglob('*') if p.is_file()]
    reverse={b:a for a,b in moves.items()}
    originals={reverse.get(p,p):p.read_bytes() for p in all_files}
    originals.update({p:b for p,b in saved_text.items() if p.is_relative_to(DOCS)})
    text_sources=[p for p in all_files if p.suffix.lower() in ['.md','.txt','.csv','.json','.bib','.py','.html']]
    # Root entry points also contain links to these documents.
    text_sources += [ROOT/n for n in ['README.md','PROJECT_STATUS.md','AGENTS.md'] if (ROOT/n).is_file()]
    original_text={reverse.get(p,p):p.read_bytes() for p in text_sources}
    original_text.update(saved_text)
    text_sources=list(original_text)
    if not archive_path.exists():
        with zipfile.ZipFile(archive_path,'w',zipfile.ZIP_DEFLATED) as archive:
            for p,data in original_text.items():archive.writestr(p.relative_to(ROOT).as_posix(),data)
    links=[]
    for p in [p for p in text_sources if p.suffix=='.md']:
        for match in PAT.finditer(original_text[p].decode('utf-8-sig')):
            raw=match.group(1).strip().strip('<>')
            target=unquote(raw.split('#',1)[0])
            if not target or re.match(r'^[a-zA-Z]+://|^mailto:',target):continue
            absolute=(p.parent/target).resolve()
            if absolute.exists() or absolute in moves:links.append((p,raw,absolute))
    # Snapshot only text; binary attachments are moved without alteration.
    for old,new in moves.items():
        new.parent.mkdir(parents=True,exist_ok=True)
        if old.exists():old.rename(new)
    changed=[]
    for old in text_sources:
        current=destination(old,moves)
        raw=original_text[old]
        try:text=raw.decode('utf-8-sig')
        except UnicodeDecodeError:continue
        original=text
        if old.suffix=='.md':
            def rewrite(match):
                token=match.group(1)
                value=token.strip().strip('<>')
                name,separator,anchor=value.partition('#')
                decoded=unquote(name)
                if not decoded or re.match(r'^[a-zA-Z]+://|^mailto:',decoded):return match.group(0)
                absolute=(old.parent/decoded).resolve()
                if not absolute.exists() and absolute not in moves:return match.group(0)
                target=destination(absolute,moves)
                if target.drive.lower()!=current.drive.lower():return match.group(0)
                if current.parent==old.parent and target==absolute:return match.group(0)
                relative=Path(os.path.relpath(target,current.parent)).as_posix()
                if '%' in name:relative=quote(relative,safe='/.:_-')
                if separator:relative+='#'+anchor
                replacement='<'+relative+'>' if token.startswith('<') or ' ' in relative else relative
                start=match.start(1)-match.start()
                end=match.end(1)-match.start()
                return match.group(0)[:start]+replacement+match.group(0)[end:]
            text=PAT.sub(rewrite,text)
        # Update literal repository paths in reader-facing text and indexes.
        # Historical scientific source, configurations, runs and evidence stay unchanged.
        for source,target in sorted(moves.items(),key=lambda kv:len(str(kv[0])),reverse=True):
            old_rel=source.relative_to(ROOT).as_posix()
            new_rel=target.relative_to(ROOT).as_posix()
            text=re.sub(r'(?<![\w/\\.\-])'+re.escape(old_rel),lambda m:new_rel,text)
            text=re.sub(r'(?<![\w/\\.\-])'+re.escape(old_rel.replace('/','\\')),lambda m:new_rel.replace('/','\\'),text)
            if old.suffix=='.csv':
                text=text.replace(source.relative_to(DOCS).as_posix(),target.relative_to(DOCS).as_posix())
        if text!=original:
            current.write_bytes((b'\xef\xbb\xbf' if raw.startswith(b'\xef\xbb\xbf') else b'')+text.encode('utf-8'))
            changed.append(current.relative_to(ROOT).as_posix())
    with open(OUT/'path_changes.csv','w',encoding='utf-8-sig',newline='') as handle:
        writer=csv.writer(handle);writer.writerow(['original_path','current_path'])
        writer.writerows((a.relative_to(ROOT).as_posix(),b.relative_to(ROOT).as_posix()) for a,b in moves.items())
    missing=[]
    for old,data in originals.items():
        current=destination(old,moves)
        if not current.is_file():missing.append(str(current))
        elif current.relative_to(ROOT).as_posix() not in changed:assert current.read_bytes()==data,str(current)
    assert not missing,missing
    regressions=[]
    for old,raw,absolute in links:
        current=destination(old,moves)
        target=destination(absolute,moves)
        if not target.exists():regressions.append([str(current),str(target)])
    assert not regressions,regressions
    result={'original_files':len(all_files),'moved_files':len(moves),'text_link_updates':len(changed),
            'preserved_binary_and_unchanged_text_bytes':True,'lost_files':missing,
            'previous_existing_targets_retained':len(links),'pinned_interface_files':sorted(PINNED),
            'changed_text_files':changed,'scientific_artifacts_modified':False}
    (OUT/'organization_result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='changed_text_files'},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
