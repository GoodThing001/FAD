from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from copy import deepcopy
from lxml import etree as E

base = Path(__file__).parent
ns = {'c': 'http://schemas.openxmlformats.org/drawingml/2006/chart'}
with ZipFile(base / 'before.pptx') as src, ZipFile(base / 'candidate.pptx') as edited:
    parts = {n: src.read(n) for n in src.namelist()}
    rel = 'ppt/slides/_rels/slide9.xml.rels'
    def rels(data):
        return sorted((x.get('Type'),x.get('Target')) for x in E.fromstring(data))
    assert rels(src.read(rel)) == rels(edited.read(rel)), 'Slide relationships changed'
    parts['ppt/slides/slide9.xml'] = edited.read('ppt/slides/slide9.xml')
    parts[rel] = edited.read(rel)
    for idx in (14, 15):
        name = f'ppt/slides/charts/chart{idx}.xml'
        original = E.fromstring(src.read(name))
        updated = E.fromstring(edited.read(name))
        original_series = original.findall('.//c:ser', ns)
        updated_series = updated.findall('.//c:ser', ns)
        assert len(original_series) == len(updated_series) == 2
        for old, new in zip(original_series, updated_series):
            old_values = old.findall('c:val/c:numRef/c:numCache/c:pt/c:v', ns)
            new_values = new.findall('c:val/c:numRef/c:numCache/c:pt/c:v', ns)
            assert [float(x.text) for x in old_values] == [float(x.text) for x in new_values]
        pairs = list(zip(original_series, updated_series))
        pairs.append((original.find('.//c:lineChart', ns), updated.find('.//c:lineChart', ns)))
        for old, new in pairs:
            labels = new.find('c:dLbls', ns)
            assert labels is not None
            previous = old.find('c:dLbls', ns)
            if previous is not None:
                old.replace(previous, deepcopy(labels))
            else:
                next_tags = ('cat', 'val', 'smooth', 'extLst') if E.QName(old).localname == 'ser' else ('dropLines', 'hiLowLines', 'upDownBars', 'marker', 'smooth', 'axId', 'extLst')
                at = next((i for i, child in enumerate(old) if E.QName(child).localname in next_tags), len(old))
                old.insert(at, deepcopy(labels))
        parts[name] = E.tostring(original, xml_declaration=True, encoding='UTF-8', standalone=True)
    note = 'ppt/notesSlides/notesSlide9.xml'
    if note in parts and note in edited.namelist():
        parts[note] = edited.read(note)
with ZipFile(base / 'candidate.pptx', 'w', ZIP_DEFLATED) as out:
    for name, data in parts.items():
        out.writestr(name, data)
print('Preserved source workbooks and unchanged slide parts; applied edited slide and chart labels.')
