"""Bounded replays, measured deployment cost, independent report and completion gate."""
import argparse,json,os,signal,subprocess,sys,time,traceback,ctypes
from pathlib import Path
import psutil
import numpy as np
import pandas as pd
from .formal_fixed import ROOT,OUT,DEV,CFG,write
from .audit_arrays import audit
from .analyze import analyze
from scripts.reproduction.rna_feature_adaptation_round16_20261027_dual3.process_accounting import ProcessInfo


def stage(module,name,plan,gpu):
    folder=OUT/'post_resources';folder.mkdir(exist_ok=True);log=folder/(name+'.log')
    start=time.perf_counter();env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    peak_rss=0.;peak_gpu=None;nvml=None;handle=None;descendants={}
    if gpu:
        nvml=ctypes.CDLL('libnvidia-ml.so.1');assert nvml.nvmlInit_v2()==0;handle=ctypes.c_void_p();assert nvml.nvmlDeviceGetHandleByIndex_v2(0,ctypes.byref(handle))==0
    with log.open('x',encoding='utf-8') as stream:
        process=subprocess.Popen([sys.executable,'-m',module],cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        while True:
            if time.time()>plan['deadline_unix']:
                for pid in descendants:
                    try:psutil.Process(pid).kill()
                    except psutil.NoSuchProcess:pass
                os.killpg(process.pid,signal.SIGKILL);process.wait();raise TimeoutError('24h_postprocess_hard_deadline')
            rss=0
            try:members=[psutil.Process(process.pid)]+psutil.Process(process.pid).children(recursive=True)
            except psutil.NoSuchProcess:members=[]
            for member in members:
                try:rss+=member.memory_info().rss;descendants[member.pid]=True
                except psutil.NoSuchProcess:pass
            peak_rss=max(peak_rss,rss/2**30)
            if rss>48*2**30:
                for member in members:
                    try:member.kill()
                    except psutil.NoSuchProcess:pass
                process.wait();raise MemoryError('postprocess_combined_host_48GiB')
            if gpu:
                count=ctypes.c_uint(256);arr=(ProcessInfo*256)();assert nvml.nvmlDeviceGetComputeRunningProcesses_v3(handle,ctypes.byref(count),arr)==0
                used=next((arr[j].usedGpuMemory for j in range(count.value) if arr[j].pid==process.pid),None)
                if used is not None:
                    peak_gpu=max(peak_gpu or 0.,used/2**30)
                    if used>28*2**30:os.killpg(process.pid,signal.SIGKILL)
            pid,status,usage=os.wait4(process.pid,os.WNOHANG)
            if pid:process.returncode=os.waitstatus_to_exitcode(status);break
            time.sleep(.05)
    result={'returncode':process.returncode,'wall_seconds':time.perf_counter()-start,'full_child_CPU_seconds':usage.ru_utime+usage.ru_stime,
            'peak_RSS_GiB':peak_rss,'GPU_process_peak_GiB':peak_gpu,'descendant_GPU_cost_recorded_in_nested_endpoint_resources':not gpu}
    write(folder/(name+'.json'),result)
    if process.returncode:raise RuntimeError('post_stage_failed_'+name)


def table(frame,columns):
    if not len(frame):return '尚无可验收结果。'
    def cell(v):
        if v is None or (isinstance(v,(float,np.floating)) and np.isnan(v)):return '—'
        return f'{v:.6f}' if isinstance(v,(float,np.floating)) else str(v).replace('|','\\|')
    return '\n'.join(['| '+' | '.join(columns)+' |','| '+' | '.join(['---']*len(columns))+' |']+
                     ['| '+' | '.join(cell(v) for v in row)+' |' for row in frame[columns].itertuples(index=False,name=None)])


def report(complete,problem):
    decision=json.loads((OUT/'stage_decision.json').read_text(encoding='utf-8'));metrics=pd.read_csv(OUT/'all_outer_per_seed.csv')
    pairs=pd.read_csv(OUT/'paired_summary.csv');mean=metrics[metrics.unit.isin(['T0','TF','A0'])].groupby(['phase','unit']).agg(n=('seed','count'),spearman=('spearman','mean'),top10_recall=('top10_recall','mean'),best10_regret=('best10_regret','mean'),mae=('mae','mean'),rmse=('rmse','mean')).reset_index()
    primary=pairs[(pairs.unit.isin(['TF','A0']))&(pairs.metric=='spearman')]
    group=pairs[(pairs.family=='group_add')&(pairs.metric=='spearman')];group.to_csv(OUT/'all_group_spearman_results.csv',index=False)
    status='COMPLETE_REDUCED_SCOPE' if complete else 'NOT_COMPLETE_REDUCED_SCOPE'
    decisions='\n'.join(f"- {arm}：有效开发收益={d['effective_development_gain']}；随机Spearman均值={d['random_mean_spearman']}；确认资格={d['confirmation_eligible']}。" for arm,d in decision['candidate_decisions'].items())
    text=f'''# 第十六轮RNA特征与TabICL适配：24小时精简实验

状态：**{status}**。本报告覆盖用户重新授权的组级加项、训练内FSEL与T0/TF/A0三臂。原全数值列任务的完成状态仍为False；列级加项、完整背景逐组删项、P12逐列删项与AF未混入本批结论。剩余列级任务另在3080准备或执行，以其独立运行及验收为准。

## 研究决定

{decisions}

固定TabICLv2＋P12仍是研究强对照；新的开发结果不等于100种子发布确认。本批不启动确认、算法实验或监控。

## 同划分排序、顶部发现及能量误差

{table(mean,['phase','unit','n','spearman','top10_recall','best10_regret','mae','rmse'])}

TF为训练内两折选组后重建固定TabICL，A0为固定P12的官方原生pinball微调。所有输出恢复到原始gbsa表值尺度；MAE/RMSE的单位随原表，不据此推断NUPACK能量单位。

主要排序比较继续使用原98.3333%校正配对区间，未因暂缓AF而放宽阈值。

{table(primary,['phase','unit','pipeline_pairs','mean_paired_delta','CI_lower','CI_upper','wins','ties','losses'])}

## 组级表示与训练内选择

全部52个最小组和预定父组共63个组加项，保留30随机与30第一片段分组划分；另有ALL、motif池、结构池及12个位点整组删项。所有组的正、负、不确定及不可识别结果见[组级完整表](../../../reports/{OUT.name}/group_increment_summary.csv)，不以重要性或树模型筛选代替。组级Spearman探索性判断同时提供点区间与共同种子重采样的max-stat同时区间；零方差单列处理，不除以0。

FSEL只用外训练内部两个同类型划分，要求两折均正、平均增益至少0.005，按平均增益、原始列数、组ID排序，最多3组；没有合格组退回P12。[选择记录](../../../reports/{OUT.name}/feature_selection_per_split.csv)和[频率](../../../reports/{OUT.name}/selection_frequency.csv)仅描述该流程，不将外测试用于选组。

## 片段外推与距离

第一片段115–119整组划分保证外测试片段未见。各个已保存预测按最近训练12位点Hamming距离1、2、至少3分层，少于20条不填排序分数。[全部分层](../../../reports/{OUT.name}/distance_per_seed.csv)及[汇总](../../../reports/{OUT.name}/distance_summary.csv)覆盖预定组、聚合表示及三个流程。

## 完整成本与独立验收

[冷流程逐种子费用](../../../reports/{OUT.name}/cost/cold_cost_per_seed.csv)先计算候选/T0比值，再取中位数；结构物理提取成本没有除以60。完整冷流程采用实际测量的物理折叠、参考/局部结构资产、所选表示装配、运行时加载、当前上下文与预测的组件口径。物理缓存可共享，费用不据共享次数摊薄。

[端到端计时](../../../reports/{OUT.name}/cost/end_to_end.csv)使用三个预定随机种子，对单条和401条分别记录环境切换、通信、特征提取、状态恢复及八视图预测。纯驻留推理另在端点组件记录，不替代端到端门槛。微调保留初始和best checkpoint及完整训练/验证轨迹；checkpoint只用于推理，不宣称精确优化器续训。

[逐预测数组审计](../../../reports/{OUT.name}/independent_array_audit.json)检查精确划分、候选ID、原始真值、八视图反变换、训练内选组、F/V/Q隔离和native选择记录；[预定独立复跑](../../../reports/{OUT.name}/post_replay/independent_model_replay.json)包括24次固定上下文重建、6次零更新复核及6个完整原生重复。完整预算与继承账见[调用预算](../../../reports/{OUT.name}/call_budget.json)及[inherited_attempts](../../../reports/{OUT.name}/inherited_attempts.json)。

## 完成范围与局限

当前数据为fad_latest_20261021，2004条唯一149nt序列，目标独立gbsa。P12为115–119、133–139的48列独热。TabICL固定2.2.0源码、同一v2回归权重、FP32、八视图、none/power、latin、outlier4、无AMP/FA3/TF32/KV缓存；唯一执行分块修订safety_factor=0.25已通过合成P12零差一致性检查。A0保持原生AdamW、pinball、训练/验证2视图、MSE早停、初始状态参与best，并在完整D重新建立部署上下文。

所有划分来自同一张表，不是独立外部验证；样本多次进入测试不产生新的独立标签。NUPACK30°C仍是暂定条件。预测不是新增MMGBSA。AF资源验收失败与未开展的列级研究不是科学负结果。{('本批完整验收通过。' if complete else '本批尚未完整验收：'+str(problem))}
'''
    # Reports live two levels below project root.
    text=text.replace('../../../reports/','../../reports/')
    target=ROOT/'docs/汇报/第十六轮RNA特征与TabICL适配_24小时精简实验报告_20261027.md'
    if target.exists():
        i=2
        while target.with_name(target.stem+f'_{i}'+target.suffix).exists():i+=1
        target=target.with_name(target.stem+f'_{i}'+target.suffix)
    target.write_text(text,encoding='utf-8');write(OUT/'report_artifact.json',{'path':str(target.relative_to(ROOT)),'status':status,'original_full_scope_complete':False})


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--partial',action='store_true');a=parser.parse_args()
    p=json.loads((CFG/'formal_plan_active.json').read_text(encoding='utf-8'));problem=None;complete=False
    try:
        result=audit(partial=a.partial)
        if result['status']=='PASS' and not a.partial:
            stage('scripts.reproduction.rna_round16_24h_r1_20261027.post_replay','independent_replays',p,True)
            stage('scripts.reproduction.rna_round16_24h_r1_20261027.post_cost','cold_and_E2E_cost',p,False)
            replay=json.loads((OUT/'post_replay/independent_model_replay.json').read_text());cost=json.loads((OUT/'cost/complete.json').read_text())
            complete=replay['status']=='PASS' and cost['status']=='COMPLETE_COST_MEASUREMENTS' and result['completed_main_units']==11280
        else:problem='incomplete main prediction/selection coverage'
    except BaseException as exc:
        problem=repr(exc);write(OUT/'postprocess_failure.json',{'reason':problem,'traceback':traceback.format_exc(),'deadline_unix':p['deadline_unix'],'time_unix':time.time()})
        if not (OUT/'all_metrics_per_seed.csv').exists():audit(partial=True)
    analyze(complete)
    from .plots import main as plots
    plots();report(complete,problem)
    write(OUT/'completion_gate.json',{'reduced_scope_complete':complete,'independent_audit_pass':complete,'expected_main_units':11280,
          'original_full_column_scope_complete':False,'deadline_met':time.time()<=p['deadline_unix'],'problem':problem})
    return 0 if complete else 4


if __name__=='__main__':sys.exit(main())
