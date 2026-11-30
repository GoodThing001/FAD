from pathlib import Path
import base64
import html
import json
import re
import zipfile
import markdown

root = Path(__file__).resolve().parents[1]
source = root / 'FMN第一阶段汇报_最终PPT逐页详解.md'
text = source.read_text(encoding='utf-8')
images = re.findall(r'!\[[^\]]*\]\(([^)]+)\)', text)
missing = []
for target in re.findall(r'\]\(([^)]+)\)', text):
    if re.match(r'^[A-Z]:/', target) and not Path(target).exists():
        missing.append(target)
if missing:
    raise ValueError(f'Missing document assets: {missing}')
assert len(images) == 10
ref = json.loads(Path('D:/PyCharm_/FAD_clean/data/latest_20261021/reference.json').read_text(encoding='utf-8'))['reference_sequence']
assert ref in text and ref[114:119] == 'GCCGA' and ref[132:139] == 'GAUGGGA'

flow = '''<figure class="flow"><ol aria-label="从序列到候选筛选的任务链条"><li>序列与已知MMGBSA</li><li>建立代理模型</li><li>预测候选评分</li><li>选择值得计算的序列</li><li>获得MMGBSA并更新模型</li></ol><figcaption>返回的新标签用于更新模型，随后进入下一批选样。</figcaption></figure>'''
html_text = re.sub(r'```mermaid\n.*?\n```', flow, text, flags=re.S)
for image_path in images:
    uri = 'data:image/png;base64,' + base64.b64encode(Path(image_path).read_bytes()).decode('ascii')
    html_text = html_text.replace(image_path, uri)
md = markdown.Markdown(extensions=['tables','fenced_code','toc'],extension_configs={'toc': {'toc_depth':'2-2'}})
body = md.convert(html_text)
body = re.sub(r'(<table>.*?</table>)', r'<div class="table-scroll">\1</div>', body, flags=re.S)
page = '''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>FMN第一阶段汇报｜最终PPT逐页详解</title><style>
:root{color-scheme:light;--navy:#293e52;--blue:#0072b2;--muted:#596b7a;--line:#dce4ea}
*{box-sizing:border-box}body{margin:0;background:#edf1f5;color:#202c36;font-family:"Microsoft YaHei","PingFang SC",sans-serif;font-size:17px;line-height:1.9}main{max-width:1120px;margin:32px auto;padding:42px 62px;background:white;border-top:9px solid var(--navy);box-shadow:0 5px 30px #17293812}h1{font-size:32px;color:var(--navy);line-height:1.45;margin-top:0}h2{font-size:26px;color:var(--navy);border-bottom:2px solid var(--line);padding-top:28px;padding-bottom:10px;margin-top:48px;scroll-margin-top:20px}h3{font-size:21px;color:var(--blue);margin-top:30px;line-height:1.6}p{margin:15px 0}a{color:#006aa7;text-decoration:none;overflow-wrap:anywhere}a:hover{text-decoration:underline}strong{font-weight:700;color:#142f47}img{width:100%;height:auto;border:1px solid #d4dde4;border-radius:4px;display:block;margin:22px auto}table{width:100%;border-collapse:collapse;font-size:15px;line-height:1.7;margin:18px 0}th{background:var(--navy);color:white;text-align:left}td,th{padding:10px 12px;border:1px solid var(--line);vertical-align:top}tr:nth-child(even) td{background:#f4f7fa}.table-scroll{overflow-x:auto}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f1f5f8;border-left:4px solid #9eb4c5;padding:16px;font-size:14px;line-height:1.8}code{font-family:Consolas,monospace;background:#eff3f6;padding:1px 4px;border-radius:3px}pre code{padding:0;background:none}li{margin:6px 0}details{background:#f0f5f8;border:1px solid #d4e1ea;border-radius:6px;padding:15px 22px;margin:24px 0}summary{font-weight:bold;color:var(--navy);cursor:pointer}.toc ul{list-style:none;padding-left:8px}.toc a{font-size:15px}.flow{margin:24px 0;background:#f4f8fb;border:1px solid var(--line);padding:20px}.flow ol{display:flex;flex-wrap:wrap;gap:10px;padding:0;list-style:none;counter-reset:step}.flow li{flex:1;min-width:145px;background:white;border:1px solid #abc1d1;padding:12px;font-size:15px;text-align:center}.flow li:before{counter-increment:step;content:counter(step) "．";font-weight:bold;color:var(--blue)}figcaption{font-size:14px;color:var(--muted)}.note{font-size:14px;color:var(--muted)}@media(max-width:760px){main{margin:0;padding:25px 20px}body{font-size:16px}h1{font-size:26px}h2{font-size:23px}table{font-size:14px}}@media print{body{background:white;font-size:11pt}main{box-shadow:none;margin:0;padding:0;max-width:none}details{display:none}h2{break-before:page}img{max-height:130mm;object-fit:contain}a{color:inherit}th{background:#e3ebf1;color:#111}tr{break-inside:avoid}}
</style></head><body><main>'''
page += '<p class="note">离线阅读版 · 图片已内嵌 · 可使用浏览器搜索定位概念</p><details open><summary>阅读目录</summary>' + md.toc + '</details>' + body + '</main></body></html>'
html_path = root / 'FMN第一阶段汇报_最终PPT逐页详解_离线阅读.html'
html_path.write_text(page,encoding='utf-8')
portable = text
for image_path in images:
    portable = portable.replace(image_path,'figures/'+Path(image_path).name)
zip_path = root / 'FMN最终PPT逐页详解_阅读包.zip'
with zipfile.ZipFile(zip_path,'w',zipfile.ZIP_DEFLATED) as out:
    out.writestr(source.name,portable)
    out.write(html_path,html_path.name)
    for image_path in images:
        out.write(image_path,'figures/'+Path(image_path).name)
print(json.dumps({'markdown_characters':len(text),'chinese_characters':len(re.findall(r'[\u4e00-\u9fff]',text)),'slide_images':len(images),'local_links_missing':missing,'html_bytes':html_path.stat().st_size,'zip_bytes':zip_path.stat().st_size,'files':[str(source),str(html_path),str(zip_path)]},ensure_ascii=False,indent=2))
