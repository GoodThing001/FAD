import fs from 'node:fs/promises';
import path from 'node:path';
import {FileBlob,PresentationFile} from 'file:///C:/Users/mmc/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs';
import {applyPresentationChartFont,finalizePresentation} from 'file:///C:/Users/mmc/.codex/plugins/cache/openai-primary-runtime/presentations/26.1017.22136/skills/presentations/container_tools/artifact_tool_utils.mjs';

const ROOT='D:/PyCharm_/FAD_clean';
const WORK=ROOT+'/docs/汇报/1029_PPT优化_20261028';
const SOURCEBUILD=WORK+'/build';
const BUILD=SOURCEBUILD+'/method_v2';
await fs.mkdir(BUILD,{recursive:true});
const SKILL='C:/Users/mmc/.codex/plugins/cache/openai-primary-runtime/presentations/26.1017.22136/skills/presentations';
const PY='C:/Users/mmc/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe';
process.env.RUNTIME_NODE_MODULES='C:/Users/mmc/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules';
const D=JSON.parse(await fs.readFile(SOURCEBUILD+'/data.json','utf8'));
const P=await PresentationFile.importPptx(await FileBlob.load(SOURCEBUILD+'/source.pptx'));
P.slides.keep([0,4]);
const blank=P.slides.items[1];
for(let i=0;i<17;i++)blank.duplicate();
const slides=P.slides.items;
const C={blue:'#37AAFF',navy:'#293E52',text:'#111111',muted:'#555555',line:'#D8E0E6',old:'#D55E00',new:'#0072B2',green:'#009E73',pale:'#EAF3F8'};
const F='华文楷体';
const FN='Times New Roman';
const chartSlides=[],tableSlides=[];
const manifest=[];

function txt(s,x,y,w,h,value,size=24,color=C.text,bold=false,align='left',font=F){
 const q=s.shapes.add({geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0},name:String(value).slice(0,36)});
 q.text=value;q.text.style={typeface:font,fontSize:size,color,bold,alignment:align,verticalAlignment:'top',autoFit:'none',wrap:'square',insets:0,lineSpacing:1.08};
 return q;
}
function base(n,title,source){
 n=n===7.5?8:n===8.5?10:n>=9?n+2:n>=8?n+1:n;
 const s=slides[n-1];
 const h=s.shapes.items.find(x=>String(x.text).includes('后续优化方向'));
 if(!h)throw new Error('Missing original title '+n);
 h.text=title;h.text.style={typeface:F,fontSize:32,bold:true,color:C.text,insets:0,autoFit:'none'};
 txt(s,1175,678,50,18,String(n-1).padStart(2,'0'),14,C.muted,false,'right',FN);
 s.speakerNotes.text=source;
 manifest.push({slide:n,title,source});
 return s;
}
function conclusion(s,text){txt(s,60,628,1155,48,text,23,C.text,true);}
function label(s,x,y,w,text,size=26){return txt(s,x,y,w,40,text,size,C.blue,true);}
function rowText(s,x,y,w,title,body,size=23){
 label(s,x,y,w,title,26);txt(s,x,y+40,w,110,body,size);
}
function table(s,x,y,w,h,values,widths,size=23){
 const t=s.tables.add({rows:values.length,columns:values[0].length,left:x,top:y,width:w,height:h,values,columnWidths:widths});
 t.borders.assign({fill:C.line,width:1,style:'solid'});
 for(let r=0;r<values.length;r++){
  t.rows[r].height=h/values.length;
  for(let c=0;c<values[0].length;c++){
   const q=t.getCell(r,c);q.fill=r===0?C.navy:(r%2?'#FFFFFF':'#F2F6F8');
   q.text.style={typeface:F,fontSize:size,color:r===0?'#FFFFFF':C.text,bold:r===0,alignment:'left',verticalAlignment:'middle',insets:8,autoFit:'none'};
  }
 }
 tableSlides.push(slides.indexOf(s)+1);return t;
}
function box(s,x,y,w,h,value,fill=C.pale,size=23){
 const q=s.shapes.add({geometry:'rect',position:{left:x,top:y,width:w,height:h},fill,line:{fill:'#9EB1BF',width:1},name:value.slice(0,25)});
 q.text=value;q.text.style={typeface:F,fontSize:size,color:C.text,alignment:'center',verticalAlignment:'middle',insets:8,autoFit:'none'};
 return q;
}
function connect(s,a,b,fromSide='right',toSide='left'){
 return s.shapes.connect(a,b,{kind:'straight',fromSide,toSide,line:{fill:'#667887',width:1.5},tail:{type:'triangle',width:'med',length:'med'}});
}
function chart(s,type,x,y,w,h,categories,series,{title='',min=0,max=.6,step=.1,format='0.00',labels=true,legend=false,labelFormat='0.0000',axisTitle='Spearman ρ',fontSize=19,...other}={}){
 const c=s.charts.add(type,{
  position:{left:x,top:y,width:w,height:h},title,titleTextStyle:{fontSize:23,fill:C.text,bold:false},
  categories,series:series.map(z=>({...z,values:z.values.map(v=>Number(v.toPrecision(12)))})),hasLegend:legend,
  legend:{position:'bottom',overlay:false,textStyle:{fontSize:19,fill:C.text}},
  chartFill:'#FFFFFF',chartLine:{fill:'none',width:0},plotAreaFill:'#FFFFFF',plotAreaLine:{fill:'none',width:0},
  xAxis:{textStyle:{fontSize,fill:C.text},line:{fill:'#777777',width:1},majorGridlines:null},
  yAxis:{min,max,majorUnit:step,numberFormatCode:format,title:{text:axisTitle,textStyle:{fontSize:20,fill:C.text}},textStyle:{fontSize:17,fill:C.muted},majorGridlines:{fill:'#E7ECEF',width:.6},line:{fill:'#777777',width:.8}},
  dataLabels:{showValue:labels,position:type==='bar'?'outEnd':'top',numberFormatCode:labelFormat,textStyle:{fontSize:19,fill:C.text,bold:true}},
  barOptions:{direction:'column',grouping:'clustered',gapWidth:100},lineOptions:{smooth:false},...other,
 });
 applyPresentationChartFont(c,{fontFamily:FN});chartSlides.push(slides.indexOf(s)+1);return c;
}
const lineSeries=(name,values,color)=>({name,values,line:{fill:color,width:2.5},marker:{symbol:'circle',size:7,fill:color}});

// 2 Dataset comparison.
{
 const s=base(2,'新旧数据集对比：模板、位点与样本空间',
 '数据来源：data/latest_20261021/dataset.csv、reference.json；归档data/archive/retired_20261021/proxy2000_v2/fad_proxy2000_v2_full.csv；docs/项目记录/新旧数据突变位点核对_20261021.md。旧数据仅作描述比较，不参加当前训练。');
 table(s,55,118,1170,345,[
  ['比较项','旧数据','当前新数据'],
  ['独立完整序列','2000条','2004条'],
  ['序列长度','141 nt','149 nt'],
  ['可变位点','13位：30–33／89–92／127–131','12位：115–119／133–139'],
  ['原始模板与固定骨架','旧141 nt体系','新149 nt原始模板，固定骨架也变化'],
  ['四碱基独立组合数','4¹³＝67,108,864','4¹²＝16,777,216'],
 ],[220,475,475],23);
 label(s,62,490,500,'当前原始序列＝后续突变的初始模板');
 txt(s,62,536,1135,65,'149 nt参考与新表首行相同，12个位点以外的137位保持一致。\n当前训练和模型比较全部使用新数据，旧模型分数不直接迁移。',24);
 conclusion(s,'数据更新改变了任务体系，样本数仅增加4条不能概括这次变化。');
}
// 3 Label distributions.
{
 const s=base(3,'新旧数据集对比：评分分布',
 '由两张保存的数据表直接计算。每个数据集的直方图计数除以该表行数和分箱宽度，显示概率密度；连线仅连接分箱中心。GBSA分箱宽5，Dock分箱宽0.5。不同体系的绝对分值分布不能解释为同一RNA改造前后的配对效果。Dock仅作描述，不作为当前代理输入。');
 for(const [i,field] of ['gbsa','dock'].entries()){
  const v=D.distributions[field];
  const series=Object.entries(v.values).map(([name,z],j)=>lineSeries(name,z.density,j?C.new:C.old));
  chart(s,'line',48+i*605,120,585,355,v.centers.map(v=>field==='dock'?v.toFixed(1):String(v)),series,{title:field==='gbsa'?'MMGBSA分布':'Docking score分布',max:field==='gbsa'?.09:1.1,step:field==='gbsa'?.03:.3,labels:false,legend:true,axisTitle:'Probability density',format:'0.00',fontSize:13});
 }
 table(s,90,500,1090,98,[['均值','旧数据','新数据'],['MMGBSA','26.11','−52.26'],['Docking score','−5.886','−11.630']],[420,335,335],21);
 conclusion(s,'两个体系的标签分布明显不同，绝对评分变化不能单独归因于模型或序列优化。');
}
// 4 Per-position frequency.
{
 const s=base(4,'新旧数据集对比：逐位点碱基频率',
 '逐碱基计数来自 docs/汇报/新数据集完整汇总_20261027/tables/23_25个变化坐标逐碱基计数.csv。旧表分母2000、新表分母2004。新115位G=1/2004。坐标为各自完整序列的1-based坐标，不表示新旧同源对齐。');
 for(const [i,dataset] of ['旧141 nt','新149 nt'].entries()){
  const rows=D.frequency.filter(r=>r['数据集']===dataset);const n=i?2004:2000;
  label(s,70+i*610,110,540,`${dataset}（n＝${n}）`,26);
  const vals=[['坐标（参考）','A','C','G','U'],...rows.map(r=>[`${r['坐标']} (${r['参考碱基']})`,...['A','C','G','U'].map(b=>{const f=r[b+'计数']/n;return (f>0&&f<.001?(f*100).toFixed(2):(f*100).toFixed(1))+'%';})])];
  const t=table(s,65+i*610,160,550,400,vals,[150,100,100,100,100],16);
  for(let r=0;r<vals.length;r++)for(let c=0;c<5;c++)t.getCell(r,c).text.insets=3;
  for(let r=1;r<vals.length;r++)for(let c=1;c<5;c++){
   const f=rows[r-1]['ACGU'[c-1]+'计数']/n;
   const rgb=[230,243,250].map((v,j)=>Math.round(v*(1-f)+[0,114,178][j]*f));
   const cell=t.getCell(r,c);cell.fill='#'+rgb.map(v=>v.toString(16).padStart(2,'0')).join('');cell.text.color=f>.55?'#FFFFFF':C.text;
  }
 }
 txt(s,65,587,1150,38,'括号内是原始模板的碱基。格内是各表样本比例。新115位G仅0.05%。',23);
 conclusion(s,'新表仅24种第一片段、1885种第二片段，观察到的组合覆盖远小于理论空间。');
}
// 5 Method overview.
{
 const s=base(5,'代理模型优化：方法与来源',
 'XGBoost: Chen & Guestrin, KDD 2016, https://arxiv.org/abs/1603.02754 。CatBoost: Prokhorenkova et al., NeurIPS 2018, https://proceedings.neurips.cc/paper/2018/hash/14491b756b3a51daac41c24863285549-Abstract.html 。Random Forests: Breiman, Machine Learning 2001, https://doi.org/10.1023/A:1010933404324 。RNA-FM: Chen et al. 2022 preprint https://arxiv.org/abs/2204.00300 ; https://github.com/ml4bio/RNA-FM 。TabICLv2: Qu et al., ICML 2026 https://proceedings.mlr.press/v306/qu26a.html 。TabPFN-v2: Hollmann et al., Nature 2025 https://www.nature.com/articles/s41586-024-08328-6 。各方法数字来自本项目保存结果，不引用论文基准代替项目结果。');
 table(s,55,123,1170,430,[
  ['方法及来源','核心方式','本项目状态'],
  ['树模型与秩融合\nXGBoost／CatBoost／RF','在当前标签上拟合树模型\n三个成员的预测名次取平均','100随机种子确认\nSpearman＝0.4905'],
  ['RNA-FM\nChen等，2022预印本','冻结RNA编码器\n表示降维后训练岭回归头','30随机＋30分组开发\n代表流程＝0.4726'],
  ['TabICLv2\nQu等，ICML 2026','表格任务预训练\n读取带标签训练上下文预测','当前固定T0＝0.5151\n30随机种子开发'],
  ['TabPFN-v2\nHollmann等，Nature 2025','学习预训练任务分布下的\n表格预测推断','尚未产出有效项目预测\n暂没有可比较分数'],
 ],[350,430,390],22);
 txt(s,70,575,1130,42,'研究顺序：新数据树模型、RNA-FM冻结表示、固定TabICLv2。',25,C.blue,true);
 conclusion(s,'模型来源与训练机制不同，选择依据是本项目的同划分结果。');
}
// 6 Stage overview, four metrics.
{
 const s=base(6,'代理模型优化：三阶段指标概览',
 '来源：brief_tables/01_三个阶段代表结果.csv。树融合随机100确认，RNA-FM与TabICL随机各30开发，片段分组各30开发。不同批次不是配对比较。Top10%=真实最低ceil(0.1n)召回；Best10 regret=预测最低10条中最低真实gbsa减测试集最低gbsa。');
 const cats=['Tree fusion','RNA-FM','TabICLv2'];
 const metrics=[['random_spearman','随机划分 Spearman ρ',.44,.54,.05,'0.0000','Spearman ρ'],['top10_recall','前10%召回率',.34,.41,.02,'0.0%','Recall'],['best10_regret','Best-10 regret',0,4.5,1,'0.00','GBSA difference'],['group_spearman','分组划分 Spearman ρ',.38,.46,.04,'0.0000','Spearman ρ']];
 metrics.forEach(([key,title,min,max,step,fmt,axis],i)=>chart(s,'line',55+(i%2)*605,112+Math.floor(i/2)*235,560,222,cats,[lineSeries('阶段均值',D.stages.map(v=>v[key]),C.new)],{title,min,max,step,format:key==='top10_recall'?'0%':'0.00',labelFormat:fmt,axisTitle:axis,fontSize:18}));
 txt(s,70,573,1135,48,'ρ：排序一致性↑；召回：真实前10%覆盖↑；regret：所选10条最好值与真实最优之差↓。\n树随机100种子确认，其余各30种子开发。拆分批次不同，连线仅示意研究过程。',19,C.muted);
 conclusion(s,'随机排序改善至约0.51，第一片段未见时仍约0.42。');
}
// 7 Tree baseline.
{
 const s=base(7,'代理模型优化：新数据树模型基线',
 'reports/dataset_refresh_20261021/final_20261024/main_confirmation_and_motif.json 。融合100随机种子平均0.4904755658，bootstrap95%CI[0.4845347691,0.4965711836]。相对RF/P配对+0.0127529526，95%CI[0.0098944050,0.0155736792]，81/0/19。相对每种子最好单模型−0.0011125，不能宣称融合超过每次最佳单模型。P=位置、K=短词、E=互作特征。');
 const m=D.tree.confirmation;
 txt(s,65,119,1090,35,'特征缩写：P为位置编码，K为短词频率，E为位点互作。',22);
 const names=['RF / P','CatBoost / PE','RF / PKE','XGB / P','Rank fusion'];
 const keys=['RF/P/all/raw','CatBoost/PE/all/raw','RF/PKE/all/raw','XGB/P/all/raw'];
 const v=keys.map(k=>m.find(z=>z.recipe===k).mean_spearman);v.push(D.tree.rank_fusion_top3.mean_spearman);
 chart(s,'bar',50,170,735,385,names,[{name:'100-seed mean',values:v,fill:C.new,points:[{idx:4,fill:C.green}]}],{title:'100随机种子确认',max:.56,step:.14,fontSize:17});
 label(s,830,160,330,'冻结树融合',27);
 txt(s,830,208,340,60,'0.4905',48,C.blue,true,'left',FN);
 txt(s,830,280,340,75,'95%区间\n[0.4845, 0.4966]',26);
 rowText(s,830,384,340,'相对RF位置编码基线','配对平均＋0.01275\n100次中81次更好',24);
 txt(s,70,570,1130,42,'95%区间描述均值估计的稳定性，不是“95%的序列预测正确”。',23);
 conclusion(s,'树模型建立约0.49的基线，下一步检验外部RNA预训练表示能否补充信息。');
}
// Tree-to-RNA-FM transition.
{
 const s=base(7.5,'方法转向一：为什么从树模型走向RNA-FM',
 '研究动机与设计解释，非新增实验结果。树融合100种子结果见reports/dataset_refresh_20261021/final_20261024/main_confirmation_and_motif.json；冻结表示与随机编码器对照见docs/汇报/第九轮冻结RNA预训练表示与条件收益实验报告_20261025.md。树模型能够学习非线性和交互，不将其描述为不适合RNA。外部表示迁移是待检验假设，不能从0.49推导出性能上限。');
 label(s,65,116,1100,'研究问题：有限标签之外，RNA预训练知识能否带来增益？',28);
 const a=box(s,65,177,350,86,'已有证据\n树融合100种子均值0.4905',C.pale,25);
 const b=box(s,465,177,350,86,'待检验假设\n全序列上下文可补充位点编码',C.pale,25);
 const c=box(s,865,177,350,86,'实验选择\n冻结RNA-FM，先测表示价值',C.pale,25);
 connect(s,a,b);connect(s,b,c);
 table(s,65,307,1150,194,[
  ['比较环节','树模型阶段','RNA-FM阶段'],
  ['输入与信息来源','位点、短词和互作等显式特征','完整149 nt经过外部预训练编码器'],
  ['本项目内拟合什么','树的分裂规则与叶节点预测','训练内降维和岭回归预测头'],
  ['主要检验','建立新数据上的可重复基线','预训练表示是否有独立增量'],
 ],[205,455,490],22);
 txt(s,65,527,1135,80,'树模型能学习非线性与位点交互，但所用特征需要显式提供。\n冻结编码器可以先检验表示价值，再决定是否值得投入更复杂的适配。',24);
 conclusion(s,'这一步改变的是序列表示与知识来源，目标是检验外部知识的迁移收益。');
}
// 8 RNA-FM.
{
 const s=base(8,'RNA-FM：具体改了什么，结果说明什么',
 'docs/汇报/第九轮冻结RNA预训练表示与条件收益实验报告_20261025.md；reports/rnafm_round9_20261025/development_mean_metrics.csv。RNA-FM第12层640维/位点，12位拼接7680维，训练内部PCA64与岭回归，三折选lambda。编码器权重未更新。原始模型 https://arxiv.org/abs/2204.00300 。');
 const q1=box(s,58,116,210,68,'149 nt完整序列');
 const q2=box(s,305,116,230,68,'冻结RNA-FM编码器');
 const q3=box(s,575,116,250,68,'12位表示／PCA 64维');
 const q4=box(s,865,116,340,68,'拼接P12／岭回归预测');
 connect(s,q1,q2);connect(s,q2,q3);connect(s,q3,q4);
 const ids=['H_P12','P12_PT_ORDERED','P12_RND_ORDERED','B_FUSION'];
 const vals=ids.map(id=>D.rnafm.find(z=>z.phase==='random'&&z.recipe_id===id).spearman);
 chart(s,'bar',55,235,765,330,['P12 + Ridge','RNA-FM + P12','Random + P12','Tree fusion'],[{name:'Spearman',values:vals,fill:C.new}],{title:'同一30次随机划分',max:.56,step:.14,fontSize:17});
 rowText(s,860,238,330,'相对树模型的改动','增加全序列编码器表示\n改用岭回归头，编码器冻结',23);
 rowText(s,860,413,330,'对照说明什么','优于仅P12的岭回归\n低于随机编码器与树融合',23);
 txt(s,65,577,1100,36,'P12＝12位点独热编码（48列）。PCA是训练内部降维，Ridge是岭回归。',22);
 conclusion(s,'优于简单岭回归，但未超过随机编码器与树融合，预训练权重价值尚未建立。');
}
// RNA-FM-to-TabICL transition.
{
 const s=base(8.5,'方法转向二：为什么从RNA-FM走向TabICL',
 'RNA-FM数值来自reports/rnafm_round9_20261025/development_mean_metrics.csv，同一30次随机划分。TabICL架构与来源沿用方法来源页。这里陈述资源优先级判断，不宣称所有RNA-FM微调无效。后续独立同划分比较用于检验TabICL收益。');
 label(s,65,113,1110,'决策依据：有预测能力，还要优于匹配对照',28);
 const ids=['H_P12','P12_PT_ORDERED','P12_RND_ORDERED','B_FUSION'];
 const vals=ids.map(id=>D.rnafm.find(z=>z.phase==='random'&&z.recipe_id===id).spearman);
 const rows=[
  ['对照对象','RNA-FM与对照的均值差','说明'],
  ['仅P12的岭回归',`＋${(vals[1]-vals[0]).toFixed(4)}`,'增加表示后优于简单回归'],
  ['相同结构的随机编码器',(vals[1]-vals[2]).toFixed(4),'尚未显示预训练权重的优势'],
  ['同划分树融合',(vals[1]-vals[3]).toFixed(4),'尚未达到替代强基线的收益'],
 ];
 table(s,65,165,1140,218,rows,[295,330,515],23);
 const a=box(s,65,428,520,108,'RNA-FM路线\n先提取RNA表示，再训练任务预测头',C.pale,26);
 const b=box(s,685,428,520,108,'TabICL路线\n直接利用表格预测预训练与带标签上下文',C.pale,26);
 connect(s,a,b);
 txt(s,65,555,1140,55,'当前任务只有12个可变位点、2004条标签，适合检验小样本表格预测方法。',24);
 conclusion(s,'优先测试与任务形式更贴近的TabICL，RNA-FM深度适配留待新的增益证据。');
}
// 9 TabICL input and matched comparison.
{
 const s=base(9,'TabICL：改预测机制，保留全部变异信息',
 'TabICLv2来源：https://proceedings.mlr.press/v306/qu26a.html 和 https://github.com/soda-inria/tabicl 。本项目软件2.2.0，tabicl-regressor-v2-20260212.ckpt。P12=12×4=48，full149 one-hot=596；固定XGBoost两者逐预测一致。第十轮paired_results.csv随机TabICL-fusion+0.0100145568，97.5%区间[0.0062851482,0.0137644154]，27/0/3。');
 label(s,62,111,1140,'改动一：RNA表示转为P12；改动二：回归头转为上下文预测',26);
 txt(s,65,157,1125,45,'12位×4种碱基＝48列，保留全部序列差异。固定模型读取训练样本与标签后预测。',23);
 const a=box(s,65,223,270,68,'12位点独热编码 P12');
 const b=box(s,390,223,370,68,'带MMGBSA标签的训练上下文');
 const c=box(s,815,223,375,68,'固定TabICLv2预测新样本');
 connect(s,a,b);connect(s,b,c);
 const ids=['B_XGB','B_FUSION','T_TABICL_P12'];
 const vals=ids.map(id=>D.tab10.find(z=>z.phase==='random'&&z.recipe_id===id).spearman);
 chart(s,'line',60,325,730,280,['XGBoost','Tree fusion','TabICLv2'],[lineSeries('Spearman',vals,C.green)],{title:'同一30次随机划分',min:.46,max:.54,step:.02,fontSize:20});
 label(s,850,354,330,'相对匹配树融合');
 txt(s,850,403,330,62,'＋0.0100',45,C.blue,true,'left',FN);
 txt(s,850,475,330,82,'30次中27次更好\n97.5%区间[0.0063, 0.0138]',23);
 conclusion(s,'同划分相对树融合提升0.0100，支持保留TabICL；压缩编码本身不等于性能提升。');
}
// 10 Adaptations.
{
 const s=base(10,'TabICL后续调整：加特征与微调能否继续改善',
 'reports/rna_round16_24h_r1_20261027/three_arm_per_seed.csv，随机与分组各30种子。T0 fixed，TF训练内附加特征选组，A0原生TabICL微调。当前配置未超过T0；不把未完成原逐列矩阵写为全部特征无效。');
 txt(s,65,115,1120,70,'T0：固定模型＋P12    TF：训练内部选择附加motif／结构组\nA0：用当前标签更新TabICL权重，并在训练内部选择保留状态',24);
 for(const [i,phase] of ['random','group'].entries()){
  const v=['T0','TF','A0'].map(id=>D.adaptation.find(z=>z.phase===phase&&z.unit===id).spearman);
  chart(s,'bar',50+i*605,215,580,355,['T0 fixed','TF selection','A0 fine-tuning'],[{name:'Spearman',values:v,fill:i?C.old:C.new}],{title:i?'第一片段分组':'随机划分',max:.6,step:.15,fontSize:17});
 }
 txt(s,65,573,1135,49,'本轮两类划分各30种子，与前页属于不同开发批次；0.5071与0.5151不代表配对提升。\nmotif指短序列模式；特征选组与微调均在训练数据内部完成。',19,C.muted);
 conclusion(s,'已测选组与微调没有形成联合改善，当前仍保留固定TabICLv2＋P12。');
}
// 11 Validation and splitting.
{
 const s=base(11,'代理模型评价：训练、验证与测试',
 'outer split：1603/401。RNA-FM common.py inner_splits为3折。round16 formal_fixed.py TF两次训练内划分。native_adapter.py A0随机训练内部10%验证，1442/161，选定权重后以全部D重建上下文。固定T0不调参/微调，不额外留验证。GroupShuffleSplit按第一片段分组，行数随组而变。');
 label(s,65,115,560,'随机任务的外层评价');
 const a=box(s,65,200,250,70,'全部2004条');
 const b=box(s,440,147,370,82,'1603条外层训练数据\n内部拟合与验证');
 const c=box(s,440,265,370,65,'401条外层测试数据');
 s.shapes.connect(a,b,{kind:'elbow',fromSide:'right',toSide:'left',line:{fill:'#667887',width:1.5},tail:{type:'triangle',width:'med',length:'med'}});
 s.shapes.connect(a,c,{kind:'elbow',fromSide:'right',toSide:'left',line:{fill:'#667887',width:1.5},tail:{type:'triangle',width:'med',length:'med'}});
 txt(s,855,163,340,145,'验证用于选参、\n特征选择和早停。\n\n测试评价选定流程。',24);
 table(s,65,370,1140,140,[['流程','训练内部验证方式'],['RNA-FM回归／TF选组','三折交叉验证／两次内部划分'],['A0微调／固定T0','约1442拟合＋161验证／固定配置直接用1603条建上下文']],[360,780],22);
 label(s,65,527,530,'随机划分：局部片段可以共享',25);
 label(s,665,527,540,'分组划分：测试第一片段未见',25);
 txt(s,65,571,535,50,'按完整序列的行随机分配。',23);
 txt(s,665,571,535,50,'115–119位相同的样本整组划分。',23);
 conclusion(s,'1603／401只描述外层划分，内部验证根据方法设置。');
}
// 12 Label learning.
{
 const s=base(12,'训练样本量：固定48列特征的学习曲线',
 'reports/tabicl_label_coverage_20261027/learning_curve_summary.csv。随机与分组各30种子、5嵌套训练量，测试集各自固定；随机Full=1603，分组Full=1519–1699，mean1598。随机800→Full平均增量0.032463，95%区间[0.026783,0.038086]，30/0/0。分组增量0.020085，区间[0.004131,0.036487]。学习曲线已完成，不外推达到0.60所需样本量。');
 const levels=['100','200','400','800','FULL'];
 const series=['random','group'].map((phase,i)=>lineSeries(i?'Group split':'Random split',levels.map(level=>D.learning.find(z=>z.phase===phase&&z.level===level).spearman),i?C.old:C.green));
 const curve=chart(s,'line',55,145,815,415,['100','200','400','800','Full'],series,{title:'训练标签量增加，输入始终48列',min:.25,max:.56,step:.1,legend:true,labelFormat:'0.000',fontSize:21});
 curve.series.getItemAt(1).dataLabels={showValue:true,position:'bottom',numberFormatCode:'0.000',textStyle:{typeface:FN,fontSize:19,fill:C.text,bold:true}};
 applyPresentationChartFont(curve,{fontFamily:FN});
 txt(s,65,550,805,25,'Full：随机1603条，分组1519–1699条。',19,C.muted);
 rowText(s,905,168,285,'随机任务','800条：0.4826\n1603条：0.5151\n配对提升0.0325',24);
 rowText(s,905,385,285,'分组任务','800条：0.3955\nFull：0.4156',24);
 txt(s,65,579,1125,40,'“标签更多”表示有MMGBSA真值的训练序列更多，不是增加输入特征。',24);
 conclusion(s,'增加训练量仍有收益，新增样本应同时关注片段覆盖与邻域密度。');
}
// 13 RankNet.
{
 const s=base(13,'训练目标探索：匹配MLP中的RankNet',
 'docs/汇报/第十四轮P12排序目标适配实验报告_20261026.md 及保存指标：MSE MLP0.441619，RankNet0.455765，同批固定TabICL0.510586。匹配容量、初始化、小批顺序、预算和有限选参规则。该实验未对TabICL直接使用RankNet。RankNet原始方法：Burges et al. Learning to Rank using Gradient Descent, ICML 2005。');
 rowText(s,65,120,510,'数值回归 MSE','训练预测MMGBSA接近真实数值。',25);
 rowText(s,680,120,510,'成对排序 RankNet','若A真值低于B，训练网络也将A排在B前。',25);
 chart(s,'bar',65,305,725,295,['MLP / MSE','MLP / RankNet','TabICLv2'],[{name:'Spearman',values:[.441619,.455765,.510586],fill:C.new,points:[{idx:2,fill:C.green}]}],{title:'相同划分的模型比较',max:.6,step:.15,fontSize:20});
 rowText(s,860,333,330,'匹配控制','网络容量、初始化\n训练预算与选参规则对应',24);
 txt(s,860,498,330,94,'MLP是普通全连接网络。\n样本对增多，\n独立标签数量保持不变。',23);
 conclusion(s,'排序损失改善了小MLP，但该配置仍低于同批TabICL。');
}
// 14 Future priorities.
{
 const s=base(14,'后续优化方向：优先级与双方分工',
 '基于现有保存结果提出的计划，周期是排期估计。生工已确认近期可提供与当前表同流程的MMGBSA。当前轮授权仅新数据贝叶斯选样离线比较，不启动新MMGBSA。新候选搜索既定条件仍为100种子确认平均Spearman>=0.60，尚未达到。');
 table(s,55,125,1170,330,[
  ['优先级','具体任务','负责方','计划周期'],
  ['当前','30种子有限池贝叶斯选样比较\n检验不确定性与KB增量','我们','实现与分析约2–3工作日\n试验GPU墙钟上限24小时'],
  ['下一步','TabPFN有效对照／一项排序适配\n针对片段泛化提出有限假设','我们','每项约2–5工作日\n按资源预检确定'],
  ['后续条件满足后','选择新序列，按同协议计算\n真值返回后重训与独立验证','我们选样与分析\n生工计算与QC','每批约1–2工作日＋T\nT为生工计算周转时间'],
 ],[145,465,225,335],22);
 label(s,65,486,1110,'生工侧需要确认的内容');
 txt(s,65,532,1130,70,'12个位点允许碱基与组合、MMGBSA协议、每批容量与周转时间。\n回传完整序列、candidate_id、评分、批次与计算状态，失败不填0。',24);
 conclusion(s,'本轮只做已有标签离线比较，新增MMGBSA计算留待后续明确预算与阶段条件。');
}
// 15 Existing retrospective evidence.
{
 const s=base(15,'后续优化依据：已有选样与反馈回放',
 'reports/surrogate_round6_20261024/confirmation_discovery_curve.csv：100种子，随机4.798，贪心0.760，配对收益4.037，95%CI[3.437,4.616]。reports/surrogate_round7_20261024/development_discovery_curve.csv：30种子，动态0.927，静态1.687，配对收益0.760，97.5%CI[0.185,1.355]。发现regret仅新增查询，相对固定P0最低真值。第六轮holdout Spearman差约−0.013。');
 const cats=['20','40','60','80','100'];
 const ser6=['random','greedy'].map((arm,i)=>lineSeries(i?'Dynamic greedy':'Random',D.replay6.filter(r=>r.strategy===arm).sort((a,b)=>a.batch-b.batch).map(r=>r.regret),i?C.green:'#888888'));
 const ser7=['B_xgb_dynamic','C_xgb_static'].map((arm,i)=>lineSeries(i?'Static ranking':'Dynamic greedy',D.replay7.filter(r=>r.arm===arm).sort((a,b)=>a.batch-b.batch).map(r=>r.mean_discovery_regret),i?C.old:C.green));
 chart(s,'line',55,130,575,350,cats,ser6,{title:'第六轮 100种子确认',max:10,step:2,axisTitle:'Discovery regret',format:'0',labels:false,legend:true});
 chart(s,'line',660,130,560,350,cats,ser7,{title:'第七轮 30种子开发',max:4.5,step:1,axisTitle:'Discovery regret',format:'0.0',labels:false,legend:true});
 txt(s,85,490,515,88,'100条查询后的regret\n随机4.798／贪心0.760\n平均发现收益4.037',24);
 txt(s,690,490,490,88,'100条查询后的regret\n静态1.687／动态0.927\n反馈重训收益0.760',24);
 txt(s,70,586,1120,35,'发现regret＝已查询候选的最低真值−初始候选池最低真值。越低越好。',22);
 conclusion(s,'低分候选发现与整体排序是不同目标，已有发现收益未同步提高holdout排序。');
}
// 16 New offline plan.
{
 const s=base(16,'后续优化方向：贝叶斯选样离线比较',
 '计划来源：docs/汇报/新数据集完整汇总_20261027/Codex执行端_新数据贝叶斯选样离线比较_20261028.md。参考Kelvin et al., NAR2026 gkag145 https://pmc.ncbi.nlm.nih.gov/articles/PMC12956344/ 。本轮P12紧凑集成为机制适配，不是完整原论文预训练复现。未启动新MMGBSA。主比较K-E与K-T，收益为对照regret-K regret，校正97.5%配对区间。');
 txt(s,65,113,1135,74,'每种子：200条初始已知＋1403条隐藏标签池＋401条隔离测试。\n30个共同新种子，每批20条、5批共100次标签揭示。',25);
 table(s,65,220,1140,280,[
  ['臂','代理与选样规则','回答的问题'],
  ['R','均匀随机','无模型选样基准'],
  ['T','固定TabICL动态贪心','当前强代理的发现效率'],
  ['E','深度集成均值动态贪心','更换代理后的匹配对照'],
  ['L','同集成0.10分位数LCB','不确定性采集规则的增量'],
  ['K','同集成LCB＋Kriging Believer','批内占位更新的增量'],
 ],[80,570,490],22);
 txt(s,65,527,1130,80,'LCB优先考虑可能更低的评分。KB用预测均值暂时占位后继续选样。\n占位值只影响批内选样，整批结束后删除，以揭示的真实标签重训。',23);
 conclusion(s,'主要检验K相对E和T能否减少发现regret，同时记录预测质量与完整计算成本。');
}
// 17 Summary.
{
 const s=base(17,'阶段结论与下一轮问题',
 '归纳自保存报告与本轮已授权离线计划。树融合确认0.4904755658；RNAFM冻结联合表示0.4725967544；同划分TabICL-fusion+0.01001456；最新T0开发0.5150811040。不同批次均值不可直接当作配对增益。尚无100种子确认>=0.60或2004条之外新MMGBSA发现证据。');
 table(s,65,128,1140,315,[
  ['研究阶段','关键证据','当前定位'],
  ['新数据树模型','100种子平均Spearman 0.4905','已确认的基线'],
  ['RNA-FM冻结表示','代表流程0.4726\n未超过同轮树融合0.4957','保留表示探索结论'],
  ['固定TabICLv2＋P12','同划分相对树融合＋0.0100\n当前T0开发均值0.5151','当前研究强对照'],
 ],[320,505,315],24);
 label(s,65,479,1130,'下一轮的核心问题',29);
 txt(s,65,531,1120,73,'在相同标签预算下，深度集成的不确定性与KB批量规则，\n能否比匹配贪心和当前TabICL更高效地找到低MMGBSA候选？',27);
 conclusion(s,'先完成离线比较，再依据证据确定是否值得投入新的MMGBSA标签。');
}

await fs.mkdir(BUILD+'/draft_preview',{recursive:true});
await fs.mkdir(WORK+'/output',{recursive:true});
await fs.writeFile(BUILD+'/slide_manifest.json',JSON.stringify(manifest,null,2));
const candidate=BUILD+'/candidate.pptx';
await (await PresentationFile.exportPptx(P)).save(candidate);
for(let i=0;i<slides.length;i++){
 const im=await slides[i].export({format:'png',scale:1.25});
 await fs.writeFile(BUILD+`/draft_preview/slide-${String(i+1).padStart(2,'0')}.png`,new Uint8Array(await im.arrayBuffer()));
}
console.log('Draft exported: '+slides.length+' slides; native chart slides '+[...new Set(chartSlides)]);
await fs.writeFile(BUILD+'/inspect.ndjson',(await P.inspect({kind:'slide,textbox,table,chart',maxChars:200000})).ndjson);
if(process.argv.includes('--finalize')){
 const result=await finalizePresentation({
  workspaceDir:WORK,candidatePath:candidate,
  finalPath:WORK+'/output/1029_数据集更新后第一阶段汇报_方法逻辑强化版.pptx',
  pythonExecutable:PY,
  integrityValidatorPath:SKILL+'/container_tools/inspect_presentation_package_integrity.py',
  layoutValidatorPath:SKILL+'/container_tools/inspect_presentation_layout_geometry.py',
  layoutArgs:['--expected-slide-size-emu','12192000,6858000',...[...new Set(tableSlides)].flatMap(n=>['--require-native-table-slide',String(n)])],
  requiredNativeTableOwnerSlides:[...new Set(tableSlides)],
  requiredNativeChartOwnerSlides:[...new Set(chartSlides)],
  materializeLiteralChartWorkbooks:true,
  verifyArtifactToolImport:true,
  receiptPath:BUILD+'/validation.json',
 });
 console.log(JSON.stringify(result));
}
