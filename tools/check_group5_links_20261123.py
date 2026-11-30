"""Check that relative markdown links in the new group5 documents resolve."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = [
    'docs/汇报/group5新增数据接收与新增收益评估_20261123.md',
    'docs/汇报/group5接入3383主线的同划分对照_20261123.md',
    'docs/汇报/group5收益偏小的归因诊断_20261123.md',
    'docs/汇报/模型侧优化_固定数据_20261123.md',
    'docs/汇报/自主优化第一轮_20261123.md',
    'docs/汇报/自主优化上限结论_20261123.md',
    'docs/汇报/验收口径变更与双指标冻结_20261124.md',
    'reports/group5_release_20261124/README.md',
    'docs/项目记录/02_数据与参考/group5返回批次接收记录_20261123.md',
    'data/measurement_returns/group5_20261123/README.md',
    'data/prepared/fad_5265_d0n_g5_20261123/README.md',
]
PATTERN = re.compile(r'\[[^\]]+\]\(([^)#]+)\)')

failures = 0
for name in DOCS:
    path = ROOT / name
    text = path.read_text(encoding='utf-8-sig')
    for target in PATTERN.findall(text):
        if target.startswith(('http://', 'https://', '#')):
            continue
        resolved = (path.parent / target).resolve()
        if not resolved.exists():
            print('MISSING', name, '->', target)
            failures += 1
print('documents', len(DOCS), 'broken_links', failures)
raise SystemExit(1 if failures else 0)
