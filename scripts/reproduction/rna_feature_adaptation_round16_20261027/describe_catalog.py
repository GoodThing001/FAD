"""Explicit legacy formulas and provenance for the finite numeric catalog."""
from pathlib import Path
import pandas as pd
from .features import OUT


def main():
    path=OUT/'feature_catalog_canonical_generated.csv';c=pd.read_csv(path).fillna('')
    H={
      'hand_hamming':'12个设计位点改变指示之和',
      'hand_cluster1_changes':'115–119五位点改变指示之和',
      'hand_cluster2_changes':'133–139七位点改变指示之和',
      'hand_transition_count':'相对当前参考发生AG/GA/CU/UC转换的位点数',
      'hand_transversion_count':'总改变数减转换数',
      'hand_gc_at_design':'12位点中G或C的数量',
      'hand_gc_delta':'12位点GC数量减当前参考对应数量',
      'hand_both_clusters_changed':'两个片段均至少改变一个位点的指示',
      'hand_reference_pairs_broken':'当前参考MFE全部配对中，当前序列碱基组合不在AU/UA/GC/CG/GU/UG的对数'}
    N={
      'nupack_full_mfe':('全长149nt的第一条最小自由能结构能量','kcal/mol'),
      'nupack_mean_paired':('mean_i(1−p_ii)','1'),
      'nupack_entropy_mean':('mean_i[−sum_j p_ij ln(max(p_ij,1e−30))]，含未配对对角','nat'),
      'nupack_entropy_std':('上述逐碱基分布熵的总体标准差，ddof=0','nat'),
      'nupack_long_range_mass':('sum_{i,j:|i−j|>20} p_ij /2；不含对角','expected pairs'),
      'nupack_cross_design_block_mass':('sum_{i=115..119,j=133..139} p_ij','expected pairs')}
    D={
      'ref_ensemble_defect':('149−sum_i p_{i,reference_partner(i)}；参考未配对伙伴为自身','nt'),
      'ref_ensemble_defect_fraction':('(149−sum_i p_{i,reference_partner(i)})/149','1'),
      'ref_target_probability':('当前序列在NUPACK下采用固定参考MFE结构的概率；不兼容参考配对时数学上为0','1'),
      'ref_target_compatible':('参考结构所有配对均为AU/UA/GC/CG/GU/UG的指示','1'),
      'ref_mfe_delta':('当前全长MFE能量减固定当前参考全长MFE能量','kcal/mol')}
    for ix,row in c.iterrows():
        key=row.feature_id;g=row.group_id;formula=row.formula;unit=row.unit
        if g=='H':
            formula='当前序列与参考在该设计位置是否不同' if key.startswith('hand_changed_') else H[key]
            unit='1' if key.startswith('hand_changed_') or key=='hand_both_clusters_changed' else 'count'
        elif g=='S' and not row.alias_of:
            _,_,p,*side=key.split('_');side='_'.join(side);p=int(p)
            fragment=f'当前序列[{p-1}:{p}]' if side.endswith('left') else f'当前序列[{p}:{p+1}]'
            formula=f'固定近似STACK表查值({fragment})'+('减参考同二核苷酸表值' if side.startswith('delta') else '')
            unit='approximate STACK scale'
        elif key in N:formula,unit=N[key]
        elif key.startswith('nupack_unpaired_'):formula='p_ii：该位置未配对边际概率';unit='1'
        elif key.startswith('nupack_entropy_') and key.split('_')[-1].isdigit():formula='−sum_j p_ij ln(max(p_ij,1e−30))，含未配对对角';unit='nat'
        elif key.startswith('nupack_pair_distance_'):formula='sum_{j≠i}p_ij |i−j| / max(1−p_ii,1e−10)';unit='nt'
        elif key.startswith('nupack_pair_'):formula='指定两个设计位点的NUPACK配对概率p_ij';unit='1'
        elif key.startswith('nupack_local_mfe_'):formula='指定截断窗口独立NUPACK MFE能量；不同于全长折叠局部注释';unit='kcal/mol'
        elif key in D:formula,unit=D[key]
        elif key.startswith('ref_correctness_'):formula='p_{i,reference_partner(i)}，固定参考未配对时取p_ii';unit='1'
        c.loc[ix,'formula']=formula;c.loc[ix,'unit']=unit
        if key.startswith('hand_'):name='参考突变描述：'+formula
        elif g=='S':name='近似堆叠描述：'+formula
        elif g.startswith('N_'):name='NUPACK结构摘要：'+formula
        elif g.startswith('D_'):name='参考结构摘要：'+formula
        else:name=formula
        c.loc[ix,'chinese_name']=name
        source='scripts/reproduction/rna_feature_adaptation_round16_20261027/features.py'
        if g[0] in ['K','W','E']:source='scripts/reproduction/refresh_features_20261021.py'
        elif g in ['H','S']:source='scripts/reproduction/refresh_reference_benchmark_20261021.py'
        elif g.startswith('N_'):source='scripts/reproduction/refresh_nupack_20261021.py'
        elif g.startswith('D_'):source='scripts/reproduction/refresh_reference_features_20261021.py'
        c.loc[ix,'definition_source']=source
        c.loc[ix,'computation_status']='GENERATED_LABEL_FREE' if not row.alias_of else 'MATHEMATICAL_ALIAS_VERIFIED'
        c.loc[ix,'evaluation_status']='NOT_RUN_RESOURCE_GATE'
        c.loc[ix,'missing_reason']='真实GBSA开发未启动：规范完整输入触发16GiB显存上限'
    c.to_csv(OUT/'feature_catalog.csv',index=False,encoding='utf-8-sig')


if __name__=='__main__':main()
