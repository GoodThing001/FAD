"""Finite catalog and exact unique input-set budget before any outer score."""
import csv,itertools,json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from .features import ROOT,OUT,TAG,POSITIONS,build_catalog,topology_checks


def write(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8');tmp.replace(path)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    active=json.loads((ROOT/'data/active_dataset.json').read_text(encoding='utf-8'))
    registry=pd.read_csv(ROOT/'data/registry.csv');entry=registry.loc[registry.dataset_id==active['dataset_id']].iloc[0]
    assert active['dataset_id']=='fad_latest_20261021'
    actual=hashlib.sha256((ROOT/active['path']).read_bytes()).hexdigest().upper()
    assert actual==active['sha256'].upper()==entry.sha256.upper()
    write(OUT/'dataset_identity.json',active)
    b,c,columns,_,seq=build_catalog();c.to_csv(OUT/'feature_catalog.csv',index=False,encoding='utf-8-sig')
    small=sorted(set(b.groups.values()));groups={g:[k for k in columns if b.groups[k]==g] for g in small}
    allgroups={**groups,**b.parents};allgroups={k:sorted(set(v)) for k,v in allgroups.items()}
    p=[f'pos{position}_{base}' for position in POSITIONS for base in 'ACGU']
    recipes=[];seen={}
    def add(rid,family,extra,drop=(),subject=''):
        features=tuple([k for k in p if k not in drop]+sorted(set(extra)))
        identical=seen.get(features,'');seen.setdefault(features,rid)
        recipes.append({'recipe_id':rid,'family':family,'subject':subject,'n_columns':len(features),
                        'feature_ids':'|'.join(features),'identical_recipe':identical})
    add('T0','baseline',[])
    for col in columns:add('ADD_COL_'+col,'column_add',[col],subject=col)
    for g,cols in sorted(allgroups.items()):
        add('ADD_GROUP_'+g,'group_add',cols,subject=g)
        add('DROP_GROUP_'+g,'full_group_drop',set(columns)-set(cols),subject=g)
    add('ALL','aggregate',columns)
    for pool in ['motif','structure']:
        add(pool.upper(),'aggregate',[k for k in columns if b.pool[b.groups[k]]==pool])
    add('MOTIF_STRUCTURE','aggregate',columns)
    for col in p:add('P_DROP_'+col,'P_column_drop',[],drop=[col],subject=col)
    for pos in POSITIONS:add('P_SITE_DROP_'+str(pos),'P_site_drop',[],drop=[f'pos{pos}_{z}' for z in 'ACGU'],subject=str(pos))
    pd.DataFrame(recipes).to_csv(OUT/'recipes.csv',index=False,encoding='utf-8-sig')
    write(OUT/'groups.json',{'minimum_groups':groups,'all_groups':allgroups,'pool_membership':b.pool,
          'P_columns':p,'extra_columns':columns})
    unique=sum(not r['identical_recipe'] for r in recipes);C=len(columns);G=len(groups);H=len(allgroups)
    largest=sorted(groups,key=lambda g:(-len(groups[g]),g))[:3]
    afcols=sorted(set().union(*(set(groups[g]) for g in largest)))
    # Six predeclared splits, one ID-selected column and one group per split.
    audits=[171001,171015,171030,173001,173015,173030]
    auditcols=[columns[i] for i in np.linspace(0,C-1,6,dtype=int)]
    auditgroups=[small[i] for i in np.linspace(0,G-1,6,dtype=int)]
    max_fixed=60*unique;inner=120*(G+1);formal_native=132
    replay_contexts=6*4;replay_predicts=6*4
    e2e_contexts=0;e2e_predicts=3*4*2
    # TF is conservatively separate even if its selected input equals a listed recipe.
    formal={'fixed_outer_contexts':max_fixed,'fixed_outer_predicts':max_fixed,
        'inner_selection_contexts':inner,'inner_selection_predicts':inner,
        'TF_outer_contexts':60,'TF_outer_predicts':60,'native_finetunes':132,'optimizer_updates':3960,
        'native_internal_contexts':4092,'native_internal_predicts':4092,'native_wrapper_F_contexts':132,
        'native_D_contexts':132,'native_outer_predicts':132,
        'independent_fixed_contexts':replay_contexts,'independent_fixed_predicts':replay_predicts,
        'zero_update_D_contexts':6,'zero_update_predicts':6,
        'E2E_new_contexts':e2e_contexts,'E2E_predicts':e2e_predicts,
        'native_training_forwards':3960,'native_training_backwards':3960,
        'native_training_logical_views':7920,
        'NUPACK_full_pairs_calls':2004,'NUPACK_full_MFE_calls':2004,
        'native_best_checkpoints':132,'native_initial_checkpoints':132,
        'deployment_states':60*4+12,'fixed_audit_states':24}
    fixedpredict=max_fixed+inner+60+replay_predicts+6+e2e_predicts+132
    formal['prediction_logical_views']=8*fixedpredict+2*4092
    tech={'native_finetunes':4,'optimizer_updates':12,'internal_contexts':16,'internal_predicts':16,
          'wrapper_F_contexts':4,'D_contexts':8,'external_predicts':16,
          'width_contexts':4,'width_predicts':4,'logical_prediction_views':192}
    write(OUT/'call_budget.json',{'status':'CATALOG_FROZEN_BEFORE_OUTER_SCORES','C':C,'G':G,'H':H,
        'recipe_rows':len(recipes),'unique_fixed_recipes':unique,
        'unde_duplicated_column_outer_contexts':60*C,'formal_caps':formal,'technical_caps':tech,
        'Q_unique_aggregate_inputs':len(set(r['feature_ids'] for r in recipes if r['family']=='aggregate')),
        'max_AF_groups':largest,'max_AF_width':48+len(afcols),'ALL_width':48+C,
        'random_seeds':list(range(171001,171031)),'group_seeds':list(range(173001,173031)),
        'audit_seeds':audits,'audit_column_ids':auditcols,'audit_group_ids':auditgroups,
        'timing_seeds':[171001,171015,171030],
        'technical_widths':[48,49,48+C,48+len(afcols)],
        'technical_stage_wall_cap_seconds':7200,'technical_GPU_wall_cap_seconds':3600,
        'formal_wall_caps':'freeze at 2x conservative per-width measured projection before outer scores',
        'stage_on_resource_failure':'NOT_COMPLETE_RESOURCE_FEASIBILITY; no silent dimension/view/seed reduction'})
    write(OUT/'array_rule_checks.json',topology_checks())
    write(OUT/'preparation_status.json',{'status':'CATALOG_READY_RAW_NUPACK_NOT_YET_GENERATED',
          'rows':len(seq),'canonical_columns':C,'raw_catalog_rows':len(c),'smallest_groups':G,'fixed_unique_recipes':unique})
    print(json.dumps({'C':C,'G':G,'H':H,'unique':unique,'ALL_width':48+C,'AF_width':48+len(afcols)}))


if __name__=='__main__':main()
