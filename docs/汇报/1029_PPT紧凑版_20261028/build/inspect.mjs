import fs from 'node:fs/promises';
import {FileBlob,PresentationFile} from 'file:///C:/Users/mmc/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs';
const p=await PresentationFile.importPptx(await FileBlob.load('D:/PyCharm_/FAD_clean/docs/汇报/1029_PPT紧凑版_20261028/build/source.pptx'));
console.log((await p.help('*',{search:'shape.delete|shapes.delete|tables.delete|deleteAll',include:['index','examples','notes'],maxChars:6000})).ndjson);
console.log((await p.inspect({kind:'layout',maxChars:4000})).ndjson);
console.log('SLIDE2',p.slides.items[1].layoutId);
