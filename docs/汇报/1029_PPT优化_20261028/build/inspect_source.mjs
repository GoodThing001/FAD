import fs from 'node:fs/promises';
import {FileBlob,PresentationFile} from 'file:///C:/Users/mmc/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs';
const dir='D:/PyCharm_/FAD_clean/docs/汇报/1029_PPT优化_20261028/build';
const p=await PresentationFile.importPptx(await FileBlob.load(dir+'/source.pptx'));
await fs.writeFile(dir+'/source_inspect.ndjson',(await p.inspect({kind:'slide,textbox,shape,image,layout',maxChars:100000})).ndjson);
for(let i=0;i<p.slides.items.length;i++){
 const s=p.slides.items[i];
 const im=await s.export({format:'png',scale:1.25});
 await fs.writeFile(dir+`/source_preview/slide-${i+1}.png`,new Uint8Array(await im.arrayBuffer()));
}
console.log('Rendered '+p.slides.items.length+' original slides');
