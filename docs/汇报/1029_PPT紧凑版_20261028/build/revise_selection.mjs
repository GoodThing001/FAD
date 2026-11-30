import fs from 'node:fs/promises';
import {execFileSync} from 'node:child_process';
import {FileBlob,PresentationFile} from 'file:///C:/Users/mmc/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs';
import {applyPresentationChartFont,finalizePresentation} from 'file:///C:/Users/mmc/.codex/plugins/cache/openai-primary-runtime/presentations/26.1017.22136/skills/presentations/container_tools/artifact_tool_utils.mjs';
const W='D:/PyCharm_/FAD_clean/docs/汇报/1029_PPT紧凑版_20261028';
const B=W+'/build/selection_revision';
const S='C:/Users/mmc/.codex/plugins/cache/openai-primary-runtime/presentations/26.1017.22136/skills/presentations';
const original=W+'/output/1029_新数据集第一阶段汇报_10页紧凑版.pptx';
await fs.mkdir(B,{recursive:true});
const snapshot=B+'/before.pptx';
try {await fs.copyFile(original,snapshot,1);} catch(e){if(e.code!=='EEXIST')throw e;}
const p=await PresentationFile.importPptx(await FileBlob.load(snapshot));
const slide=p.slides.items[8];
await fs.writeFile(B+'/before.ndjson',(await p.inspect({kind:'slide,shape,chart',maxChars:150000})).ndjson);
console.log('charts',slide.charts.items.map(c=>({id:c.id,series:c.series.items.map(z=>({name:z.name,values:z.values}))})));
for(let ci=0;ci<slide.charts.items.length;ci++){
 const c=slide.charts.items[ci];
 c.dataLabels={showValue:true,position:'top',numberFormatCode:'0.000',textStyle:{fontSize:18,bold:true,fill:'#111111'}};
 for(let si=0;si<c.series.items.length;si++){
  c.series.items[si].dataLabels={showValue:true,position:ci===1&&si===0?'bottom':'top',numberFormatCode:'0.000',textStyle:{fontSize:18,bold:true,fill:ci===1?(si===0?'#008867':'#B54E00'):'#111111'}};
 }
 applyPresentationChartFont(c,{fontFamily:'Times New Roman'});
}
function replace(prefix,text,{size=21,height=76,top=410}={}){
 const q=slide.shapes.items.find(s=>s.name?.startsWith(prefix));
 if(!q)throw Error('Missing shape: '+prefix);
 q.text=text;
 q.position={...q.position,top,height};
 q.text.style={typeface:'华文楷体',fontSize:size,color:'#111111',alignment:'left',verticalAlignment:'top',autoFit:'none',wrap:'square',insets:0,lineSpacing:1.08};
 return q;
}
replace('100条查询：随机','随机选样：每批随机抽取20条。\n动态贪心：每批选预测评分最低的20条，\n获得真实评分后重新训练，再选下一批。');
replace('100条查询：静态','静态排序：只训练一次，始终按初始排序选。\n动态贪心：每批获得真实评分后更新模型，\n重新排序，再选择下一批20条。',{size:20.5});
const kb=replace('下一步问题','下一步：不确定性＋KB\nKB = Kriging Believer\n用预测值临时代替未返回的标签\n逐个选满一批，返回后换成真值',{size:19,height:97,top:526});
kb.text.style={typeface:'华文楷体',fontSize:19,color:'#111111',alignment:'center',verticalAlignment:'middle',autoFit:'none',wrap:'square',insets:5,lineSpacing:1.08};
for(const prefix of ['已有证据','公平比较']){
 const q=slide.shapes.items.find(s=>s.name?.startsWith(prefix));
 q.position={...q.position,top:526,height:97};
}
slide.speakerNotes.text=String(slide.speakerNotes.text)+'\nKB（Kriging Believer）：在同一批标签尚未返回时，以预测均值临时充当所选候选的标签，更新批内选择状态后继续选样；真实评分返回后替换临时标签。';
const candidate=B+'/candidate.pptx';
await (await PresentationFile.exportPptx(p)).save(candidate);
execFileSync('python',['-X','utf8',B+'/preserve_package.py'],{stdio:'inherit'});
const im=await slide.export({format:'png',scale:1.25});
await fs.writeFile(B+'/preview.png',new Uint8Array(await im.arrayBuffer()));
if(process.argv.includes('--finalize')){
 process.env.RUNTIME_NODE_MODULES='C:/Users/mmc/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules';
 const r=await finalizePresentation({workspaceDir:W,candidatePath:candidate,finalPath:W+'/output/1029_新数据集第一阶段汇报_10页紧凑版_图注更新.pptx',pythonExecutable:'C:/Users/mmc/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe',integrityValidatorPath:S+'/container_tools/inspect_presentation_package_integrity.py',layoutValidatorPath:S+'/container_tools/inspect_presentation_layout_geometry.py',layoutArgs:['--expected-slide-size-emu','12192000,6858000',...[2,3,5,7,10].flatMap(n=>['--require-native-table-slide',String(n)])],requiredNativeTableOwnerSlides:[2,3,5,7,10],requiredNativeChartOwnerSlides:[2,4,5,6,7,8,9],requiredEmbeddedWorkbookChartOwnerSlides:[2,4,5,6,7,8,9],verifyArtifactToolImport:true,receiptPath:B+'/validation.json'});
 console.log(JSON.stringify({finalPath:r.finalPath,integrity:r.packageIntegrity,chartValidation:r.nativeChartValidation}));
}
