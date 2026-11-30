import fs from 'node:fs/promises';
import path from 'node:path';
import {FileBlob,PresentationFile} from 'file:///C:/Users/mmc/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs';
import {applyPresentationChartFont,finalizePresentation} from 'file:///C:/Users/mmc/.codex/plugins/cache/openai-primary-runtime/presentations/26.1017.22136/skills/presentations/container_tools/artifact_tool_utils.mjs';

const ROOT='D:/PyCharm_/FAD_clean';
const WORK=ROOT+'/docs/汇报/1029_PPT紧凑版_20261028';
const BUILD=WORK+'/build';
const SKILL='C:/Users/mmc/.codex/plugins/cache/openai-primary-runtime/presentations/26.1017.22136/skills/presentations';
const PY='C:/Users/mmc/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe';
process.env.RUNTIME_NODE_MODULES='C:/Users/mmc/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules';
const D=JSON.parse(await fs.readFile(ROOT+'/docs/汇报/1029_PPT优化_20261028/build/data.json','utf8'));
const P=await PresentationFile.importPptx(await FileBlob.load(BUILD+'/source.pptx'));
P.slides.keep([0]);
for(let i=0;i<9;i++)P.slides.add({layout:'空白'});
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
 const s=slides[n-1];
 s.background.fill='#FFFFFF';
 for(const [left,top,width,height] of [[0,0,1280,20],[0,700,1280,20],[0,20,32,680],[1248,20,32,680]])
  s.shapes.add({geometry:'rect',position:{left,top,width,height},fill:C.navy,line:{fill:'none',width:0},name:'深蓝页边框'});
 const h=s.shapes.add({geometry:'roundRect',position:{left:32,top:20,width:1216,height:59},fill:'#FFFFFF',line:{fill:C.navy,width:1},borderRadius:8,name:'标题框'});
 txt(s,42,32,1170,40,title,32,C.text,true);
 txt(s,1175,678,50,18,String(n-1).padStart(2,'0'),14,C.muted,false,'right',FN);
 s.speakerNotes.text=source;
 manifest.push({slide:n,title,source});return s;
}
function conclusion(s,text){txt(s,60,640,1155,38,text,23,C.text,true);}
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

// 2 Data identity and score distributions.
{
 const s=base(2,'数据｜模板、突变位点与评分分布均发生变化',
 '合并用户PPT第2、3页。数据：data/latest_20261021/dataset.csv、reference.json、旧归档proxy2000_v2。原始序列来自FMN核糖开关突变信息.docx。旧新均值来自已保存数据统计。分布为分箱概率密度，gbsa箱宽5、dock箱宽0.5。Dock仅描述，不作为当前代理输入。');
 table(s,65,108,1140,163,[
  ['比较项','旧数据','当前新数据'],
  ['样本／长度','2000条／141 nt','2004条／149 nt'],
  ['可变位置','13位：30–33／89–92／127–131','12位：115–119／133–139'],
  ['原始模板与理论空间','旧骨架；4¹³＝67,108,864','新骨架；4¹²＝16,777,216'],
 ],[210,465,465],21);
 txt(s,65,283,1140,32,'新149 nt原始序列就是突变初始模板，与新表首行一致；12个位点外的137位恒定。',22);
 for(const [i,field] of ['gbsa','dock'].entries()){
  const d=D.distributions[field];
  const series=Object.entries(d.values).map(([name,z],j)=>lineSeries(name,z.density,j?C.new:C.old));
  chart(s,'line',48+i*605,323,585,252,d.centers.map(v=>field==='dock'?v.toFixed(1):String(v)),series,{title:field==='gbsa'?'MMGBSA分布':'Docking score分布',max:field==='gbsa'?.09:1.1,step:field==='gbsa'?.03:.3,labels:false,legend:true,axisTitle:'Density',format:'0.00',fontSize:12});
 }
 txt(s,95,590,525,32,'MMGBSA均值：旧26.11／新−52.26',23);
 txt(s,700,590,500,32,'Docking均值：旧−5.886／新−11.630',23);
 conclusion(s,'新旧体系不同：当前训练全部用新数据，绝对评分变化不能直接视为优化收益。');
}
// 3 Position frequencies and observed coverage.
{
 const s=base(3,'数据｜逐位点碱基分布与实际覆盖空间',
 '合并用户PPT第4页数据与覆盖结论。频率来源docs/汇报/新数据集完整汇总_20261027/tables/23_25个变化坐标逐碱基计数.csv。旧2000、新2004为分母；坐标按各自完整序列1-based。新第一片段24种、第二片段1885种。115G为1条；116/117逐行相同。');
 for(const [i,dataset] of ['旧141 nt','新149 nt'].entries()){
  const rows=D.frequency.filter(r=>r['数据集']===dataset),n=i?2004:2000;
  label(s,70+i*610,105,550,`${dataset}（n＝${n}）`,25);
  const vals=[['坐标（参考）','A','C','G','U'],...rows.map(r=>[`${r['坐标']} (${r['参考碱基']})`,...['A','C','G','U'].map(b=>{const f=r[b+'计数']/n;return (f>0&&f<.001?(f*100).toFixed(2):(f*100).toFixed(1))+'%';})])];
  const t=table(s,65+i*610,145,550,396,vals,[150,100,100,100,100],16);
  for(let r=0;r<vals.length;r++)for(let c=0;c<5;c++)t.getCell(r,c).text.insets=3;
  for(let r=1;r<vals.length;r++)for(let c=1;c<5;c++){
   const f=rows[r-1]['ACGU'[c-1]+'计数']/n;
   const rgb=[230,243,250].map((v,j)=>Math.round(v*(1-f)+[0,114,178][j]*f));
   const cell=t.getCell(r,c);cell.fill='#'+rgb.map(v=>v.toString(16).padStart(2,'0')).join('');cell.text.color=f>.55?'#FFFFFF':C.text;
  }
 }
 txt(s,65,558,1140,32,'括号内为原始模板碱基；格内为样本比例。115位G仅0.05%，116与117位逐行相同。',21);
 label(s,65,596,1150,'实际覆盖：第一片段24种／第二片段1885种／完整序列2004条',25);
 conclusion(s,'理论空间不等于已测空间，后续补充样本需要同时关注片段和组合覆盖。');
}
// 4 Tree baseline to RNA-FM: mechanism and matched evidence.
{
 const s=base(4,'方法｜树模型建立基线，RNA-FM检验外部知识增量',
 '合并用户PPT第7–9页。树确认：reports/dataset_refresh_20261021/final_20261024/main_confirmation_and_motif.json。RNAFM：reports/rnafm_round9_20261025/development_mean_metrics.csv；docs/汇报/第九轮冻结RNA预训练表示与条件收益实验报告_20261025.md。来源：Random Forests Breiman2001；XGBoost Chen&Guestrin KDD2016；CatBoost Prokhorenkova NeurIPS2018；RNA-FM Chen et al.2022 https://arxiv.org/abs/2204.00300 https://github.com/ml4bio/RNA-FM 。第12层640维/位点，12位7680维，训练内PCA64＋岭回归三折选参。编码器冻结，不是微调。');
 const a=box(s,65,111,350,93,'树模型\n位点／短词／互作特征\n由当前标签学习非线性规则',C.pale,22);
 const b=box(s,465,111,350,93,'转向原因\n已有基线约0.49\n检验外部RNA知识能否补充信息',C.pale,22);
 const c=box(s,865,111,350,93,'RNA-FM具体改动\n149 nt→冻结编码器\n12位表示→PCA64＋P12＋岭回归',C.pale,22);
 connect(s,a,b);connect(s,b,c);
 const m=D.tree.confirmation,keys=['RF/P/all/raw','CatBoost/PE/all/raw','RF/PKE/all/raw','XGB/P/all/raw'];
 const v=keys.map(k=>m.find(z=>z.recipe===k).mean_spearman);v.push(D.tree.rank_fusion_top3.mean_spearman);
 chart(s,'bar',50,225,580,300,['RF/P','CAT/PE','RF/PKE','XGB/P','Fusion'],[{name:'Spearman',values:v,fill:C.new,points:[{idx:4,fill:C.green}]}],{title:'树模型：100随机种子确认',max:.56,step:.14,fontSize:16});
 const ids=['H_P12','P12_PT_ORDERED','P12_RND_ORDERED','B_FUSION'];
 chart(s,'bar',655,225,575,300,['P12+Ridge','RNA-FM','Random enc.','Fusion'],[{name:'Spearman',values:ids.map(id=>D.rnafm.find(z=>z.phase==='random'&&z.recipe_id===id).spearman),fill:C.new}],{title:'RNA-FM：同一30次随机划分',max:.56,step:.14,fontSize:16});
 txt(s,65,540,555,79,'融合0.4905，95%区间[0.4845, 0.4966]\n相对RF/P平均＋0.01275，81/100次更好\nP：位置；K：短词；E：互作',21);
 txt(s,680,540,530,79,'RNA-FM相对P12岭回归＋0.0157\n相对随机编码器−0.0100／树融合−0.0231\nPCA为降维，P12为12位点48列独热编码',21);
 conclusion(s,'树模型是有效基线；RNA-FM有预测能力，但预训练权重的增量尚未建立。');
}
// 5 Why TabICL, what changed, and same-split result.
{
 const s=base(5,'方法｜转向TabICL：改变预测机制，保留全部变异信息',
 '合并用户PPT第5、10、11页。TabICLv2 Qu/Holzmüller/Varoquaux/Le Morvan ICML2026 https://proceedings.mlr.press/v306/qu26a.html https://github.com/soda-inria/tabicl 。软件2.2.0，tabicl-regressor-v2-20260212.ckpt。TabPFNv2 Hollmann et al Nature637:319–326 2025 https://www.nature.com/articles/s41586-024-08328-6 https://github.com/PriorLabs/TabPFN 。同划分数据reports/tabicl_round10_20261025/execution/summary.csv、paired_results.csv；TabICL-fusion+0.0100145568，97.5%CI[0.0062851482,0.0137644154]，27/0/3。固定XGBoost全149one-hot与P12逐预测一致。');
 table(s,65,109,1140,137,[
  ['比较环节','RNA-FM路线','TabICLv2路线'],
  ['迁移什么知识','RNA序列上下文表示','合成表格任务的预测经验'],
  ['本项目怎么使用','冻结编码器＋训练岭回归头','固定模型＋带标签训练上下文'],
 ],[210,465,465],22);
 label(s,65,265,1140,'转向依据：RNA-FM未超过匹配对照，当前12位点任务适合检验表格预训练',25);
 const a=box(s,65,309,290,59,'12位×4碱基＝48列P12',C.pale,22);
 const b=box(s,410,309,370,59,'训练序列＋MMGBSA标签',C.pale,22);
 const c=box(s,835,309,370,59,'固定TabICLv2预测新样本',C.pale,22);
 connect(s,a,b);connect(s,b,c);
 const ids=['B_XGB','B_FUSION','T_TABICL_P12'];
 chart(s,'line',58,386,735,217,['XGBoost','Tree fusion','TabICLv2'],[lineSeries('Spearman',ids.map(id=>D.tab10.find(z=>z.phase==='random'&&z.recipe_id===id).spearman),C.green)],{title:'同一30次随机划分',min:.46,max:.54,step:.02,fontSize:19});
 label(s,850,400,350,'相对树融合＋0.0100',28);
 txt(s,850,447,350,85,'27/30次更好\n97.5%区间[0.0063, 0.0138]\n区间衡量平均增益不确定性',21);
 txt(s,850,548,350,53,'TabPFN-v2：同类表格基础模型\n目前尚无有效项目对照分数',19,C.muted);
 txt(s,65,610,1140,27,'TabICLv2：Qu等，ICML 2026。48列保留当前全部变异；压缩编码本身不等于性能提升。',18,C.muted);
 conclusion(s,'选择TabICL的直接依据是同划分收益，当前保留固定TabICLv2＋P12。');
}
// 6 Stage results.
{
 const s=base(6,'结果｜三阶段指标：排序、顶部召回与候选发现',
 '合并用户PPT第6、18页。来源brief_tables/01_三个阶段代表结果.csv。树随机100确认，RNAFM和TabICL随机30开发，分组各30开发；不同批次不可当配对。Top10召回为真实最低ceil(0.1n)覆盖率。best10 regret为预测最低10条中的最低真实gbsa减测试集最低gbsa。分组按115–119第一片段完整组合分组。');
 const cats=['Tree fusion','RNA-FM','TabICLv2'];
 const met=[['random_spearman','随机划分 Spearman ρ',.44,.54,.05,'0.0000','Spearman ρ'],['top10_recall','前10%召回率',.34,.41,.02,'0.0%','Recall'],['best10_regret','Best-10 regret',0,4.5,1,'0.00','GBSA difference'],['group_spearman','分组划分 Spearman ρ',.38,.46,.04,'0.0000','Spearman ρ']];
 met.forEach(([key,title,min,max,step,fmt,axis],i)=>chart(s,'line',55+(i%2)*605,105+Math.floor(i/2)*236,560,222,cats,[lineSeries('阶段均值',D.stages.map(v=>v[key]),C.new)],{title,min,max,step,format:key==='top10_recall'?'0%':'0.00',labelFormat:fmt,axisTitle:axis,fontSize:18}));
 txt(s,65,574,1140,57,'ρ：排序一致性↑；召回：真实前10%覆盖↑；regret：选中10条最好值与真实最优之差↓。\n树随机100种子确认，其余随机30种子开发；分组各30种子。跨轮连线仅示研究过程。',20,C.muted);
 conclusion(s,'随机排序提升至约0.51，第一片段未见时仍约0.42；不同指标反映不同能力。');
}
// 7 Adaptation and ranking losses.
{
 const s=base(7,'结果｜加特征、微调与排序目标的增量比较',
 '合并用户PPT第12、15页。T0/TF/A0：reports/rna_round16_24h_r1_20261027/three_arm_per_seed.csv，30随机+30分组。TF组级选择，原完整逐列矩阵未全部完成。RankNet：docs/汇报/第十四轮P12排序目标适配实验报告_20261026.md；MSE0.441619，RankNet0.455765，匹配TabICL0.510586。R-M+0.014146，97.5%CI[0.009257,0.019063]；R-T-0.054822。RankNet并非作用在TabICL上。');
 table(s,65,107,1140,142,[
  ['方案','改变什么','保持什么'],
  ['T0：固定模型','直接读取带标签训练上下文','P12输入，模型权重不变'],
  ['TF：特征选组','训练内部选择附加motif／结构特征','TabICL权重不变'],
  ['A0：原生微调','当前标签更新权重，内部验证选择状态','仍使用P12输入'],
 ],[225,550,365],20);
 for(const [i,phase] of ['random','group'].entries()){
  chart(s,'bar',45+i*402,276,390,265,['T0','TF','A0'],[{name:'Spearman',values:['T0','TF','A0'].map(id=>D.adaptation.find(z=>z.phase===phase&&z.unit===id).spearman),fill:i?C.old:C.new}],{title:i?'第一片段分组':'随机划分',max:.6,step:.15,fontSize:18});
 }
 chart(s,'bar',850,276,380,265,['MSE','RankNet','TabICL'],[{name:'Spearman',values:[.441619,.455765,.510586],fill:C.new,points:[{idx:2,fill:C.green}]}],{title:'匹配MLP排序目标',max:.6,step:.15,fontSize:17});
 txt(s,65,548,750,72,'motif为短序列模式；特征选择与早停均在训练内部。\nT0随机0.5151，TF与A0未形成整体改善。\n本轮与前页TabICL比较属于不同开发批次。',21);
 txt(s,865,548,350,72,'MSE拟合数值；RankNet学习成对顺序。\n匹配MLP提升0.0141，\n但仍低于同批TabICL。',20);
 conclusion(s,'现有附加特征与微调未替代固定T0；排序目标对小MLP有效，但未超过强对照。');
}
// 8 Learning curves and evaluation mechanics.
{
 const s=base(8,'结果｜增加标签仍有收益，片段泛化仍是重点',
 '合并用户PPT第13、14页。reports/tabicl_label_coverage_20261027/learning_curve_summary.csv；固定48列，每个种子固定测试集，训练量嵌套。随机Full1603，分组Full1519–1699；随机800→Full+0.032463，95%CI[0.026783,0.038086]，30/0/0。RNAFM内部3折、TF内部两次划分、A0约1442/161；T0固定配置建立上下文。');
 const series=['random','group'].map((phase,i)=>lineSeries(i?'Group split':'Random split',['100','200','400','800','FULL'].map(level=>D.learning.find(r=>r.phase===phase&&String(r.level)===level).spearman),i?C.old:C.green));
 const curve=chart(s,'line',48,121,750,385,['100','200','400','800','Full'],series,{title:'训练样本量增加，输入始终48列',min:.25,max:.56,step:.1,legend:true,labelFormat:'0.000',fontSize:19});
 curve.series.getItemAt(1).dataLabels={showValue:true,position:'bottom',numberFormatCode:'0.000',textStyle:{typeface:FN,fontSize:18,fill:C.text,bold:true}};
 label(s,840,111,360,'训练、验证与测试',26);
 const a=box(s,850,167,340,51,'2004条完整数据',C.pale,22);
 const b=box(s,840,280,220,80,'1603条训练侧\n内部拟合与验证',C.pale,21);
 const c=box(s,1080,280,140,80,'401条\n外层测试',C.pale,22);
 s.shapes.connect(a,b,{kind:'elbow',fromSide:'bottom',toSide:'top',line:{fill:'#667887',width:1.5},tail:{type:'triangle',width:'med',length:'med'}});
 s.shapes.connect(a,c,{kind:'elbow',fromSide:'bottom',toSide:'top',line:{fill:'#667887',width:1.5},tail:{type:'triangle',width:'med',length:'med'}});
 txt(s,840,413,370,95,'RNA-FM：训练内三折验证\nTF：训练内两次划分\nA0：约1442拟合＋161验证\nT0：1603条直接建立上下文',20);
 txt(s,65,526,740,76,'随机800→1603条：0.4826→0.5151，配对＋0.0325。\n分组800→Full：0.3955→0.4156。\nFull：随机1603条；分组1519–1699条。',22);
 txt(s,840,526,380,80,'随机：按完整序列的行划分。\n分组：115–119位相同样本整组划分。\n测试第一片段未见。',20);
 conclusion(s,'“标签更多”是有MMGBSA真值的序列更多；补样需兼顾数量与片段覆盖。');
}
// 9 Offline selection evidence and next hypothesis.
{
 const s=base(9,'后续｜从预测排序推进到有限标签下的选样效率',
 '合并用户PPT第17页和后续核心问题。reports/surrogate_round6_20261024/confirmation_discovery_curve.csv：100种子，发现regret随机4.798、贪心0.760，平均收益4.03795%CI[3.437,4.616]；holdout rho约-0.013。reports/surrogate_round7_20261024/development_discovery_curve.csv：30种子动态0.927静态1.687，收益0.76097.5%CI[0.185,1.355]。这是已有表真值回放。下一轮参考Kelvin et al NAR2026 gkag145 https://pmc.ncbi.nlm.nih.gov/articles/PMC12956344/ ，具体执行方案docs/汇报/新数据集完整汇总_20261027/Codex执行端_新数据贝叶斯选样离线比较_20261028.md。');
 const cats=['20','40','60','80','100'];
 const s6=['random','greedy'].map((arm,i)=>lineSeries(i?'Dynamic greedy':'Random',D.replay6.filter(r=>r.strategy===arm).sort((a,b)=>a.batch-b.batch).map(r=>r.regret),i?C.green:'#888888'));
 const s7=['B_xgb_dynamic','C_xgb_static'].map((arm,i)=>lineSeries(i?'Static ranking':'Dynamic greedy',D.replay7.filter(r=>r.arm===arm).sort((a,b)=>a.batch-b.batch).map(r=>r.mean_discovery_regret),i?C.old:C.green));
 chart(s,'line',55,108,575,292,cats,s6,{title:'贪心对随机：100种子确认',max:10,step:2,axisTitle:'Discovery regret',format:'0',labels:false,legend:true});
 chart(s,'line',660,108,560,292,cats,s7,{title:'动态对静态：30种子开发',max:4.5,step:1,axisTitle:'Discovery regret',format:'0.0',labels:false,legend:true});
 txt(s,85,414,520,60,'100条查询：随机4.798／贪心0.760\n平均发现收益4.037',23);
 txt(s,690,414,500,60,'100条查询：静态1.687／动态0.927\n反馈重训收益0.760',23);
 txt(s,65,490,1140,32,'发现regret＝新增查询的最低真值−初始候选池最低真值；越低越好。查询是揭示已有标签。',20,C.muted);
 const a=box(s,65,538,350,73,'已有证据\n贪心选样与反馈重训有发现收益',C.pale,22);
 const b=box(s,465,538,350,73,'下一步问题\n不确定性与KB能否提供额外增量',C.pale,22);
 const c=box(s,865,538,350,73,'公平比较\n相同划分、标签预算与评价规则',C.pale,22);
 connect(s,a,b);connect(s,b,c);
 conclusion(s,'已有发现收益未同步提高整体排序，下一轮同时评价发现、预测质量与计算成本。');
}
// 10 Roadmap, collaboration and closing findings.
{
 const s=base(10,'后续｜有序优化、数据协作与阶段结论',
 '合并用户PPT第16、18页，保留用户新增的主动选样或随机补充新序列两种后续方式。周期为排期估计。当前仅授权新数据贝叶斯有限池离线比较，无新增MMGBSA。30种子200初始/1403池/401holdout，每批20共5批，1GPU24h硬预算；该执行细节来源完整指令。原有100种子rho>=.60的新搜索阶段条件未达到。');
 table(s,65,108,1140,217,[
  ['优先级','具体任务','计划周期'],
  ['当前','30种子有限池贝叶斯选样比较\n检验不确定性与KB的额外作用','实现与分析约2–3工作日'],
  ['下一步','TabPFN有效对照／一项排序适配\n围绕片段泛化提出有限假设','每项约2–5工作日\n按资源预检确定'],
  ['后续条件满足后','主动选择新序列，或随机补充新序列\n同协议MMGBSA返回后重训与独立验证','每批约1–2工作日＋T\nT为计算周转时间'],
 ],[175,635,330],21);
 label(s,65,348,555,'生工侧确认与回传',25);
 txt(s,65,390,560,116,'设计规则：各位点可选碱基、组合限制。\n计算安排：每批能算多少条、多久返回。\n结果字段：完整序列、候选编号、MMGBSA、\n批次与成功／失败状态；失败值留空。',22);
 label(s,690,348,510,'本轮离线比较怎么做',25);
 txt(s,690,390,510,116,'200条初始已知＋1403条隐藏候选池。\n401条隔离测试；每批20条，共5批。\n比较TabICL贪心与深度集成选样。\nKB用预测值临时占位，批后换成真值。',22);
 table(s,65,535,1140,76,[
  ['树模型','RNA-FM','当前TabICL'],
  ['100种子基线0.4905','冻结表示未超过匹配强对照','同划分＋0.0100；开发均值0.5151'],
 ],[350,350,440],21);
 conclusion(s,'先完成已有标签的离线比较，再决定新增MMGBSA投入；本轮不启动新的计算。');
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
console.log('Draft exported: '+slides.length+' slides; charts '+chartSlides.length);
await fs.writeFile(BUILD+'/inspect.ndjson',(await P.inspect({kind:'slide,textbox,table,chart',maxChars:200000})).ndjson);
if(process.argv.includes('--finalize')){
 const result=await finalizePresentation({
  workspaceDir:WORK,candidatePath:candidate,
  finalPath:WORK+'/output/1029_新数据集第一阶段汇报_10页紧凑版.pptx',
  pythonExecutable:PY,
  integrityValidatorPath:SKILL+'/container_tools/inspect_presentation_package_integrity.py',
  layoutValidatorPath:SKILL+'/container_tools/inspect_presentation_layout_geometry.py',
  layoutArgs:['--expected-slide-size-emu','12192000,6858000',...[...new Set(tableSlides)].flatMap(n=>['--require-native-table-slide',String(n)])],
  requiredNativeTableOwnerSlides:[...new Set(tableSlides)],
  requiredNativeChartOwnerSlides:[...new Set(chartSlides)],
  materializeLiteralChartWorkbooks:true,verifyArtifactToolImport:true,
  receiptPath:BUILD+'/validation.json',
 });
 console.log(JSON.stringify(result));
}

