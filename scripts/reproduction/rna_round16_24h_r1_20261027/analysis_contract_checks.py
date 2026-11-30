"""Synthetic record checks for paired summaries and incomplete-cost decisions."""
import json,tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from . import analyze as module
from .formal_fixed import OUT,write


def main():
    with tempfile.TemporaryDirectory(prefix='analysis_contract_',dir=OUT) as temp:
        base=Path(temp);(base/'seeds').mkdir();(base/'cfg').mkdir()
        original=(module.OUT,module.DEV,module.CFG);module.OUT=base;module.DEV=base;module.CFG=base/'cfg'
        p={'random_seeds':list(range(30)),'group_seeds':list(range(30,60))}
        (base/'cfg/formal_plan_active.json').write_text(json.dumps(p),encoding='utf-8')
        pd.DataFrame([{'recipe_id':'T0','family':'baseline'},{'recipe_id':'ADD_GROUP_X','family':'group_add'},{'recipe_id':'ADD_GROUP_ZERO','family':'group_add'}]).to_csv(base/'recipes.csv',index=False)
        records=[]
        for seed in range(60):
            for unit,gain,ident in [('T0',0.,True),('ADD_GROUP_X',.01,True),('ADD_GROUP_ZERO',0.,False),('TF',.02,True),('A0',-.01,True)]:
                records.append({'phase':'random' if seed<30 else 'group','seed':seed,'unit':unit,'stage':'outer','recipe_id':unit,'identifiable':ident,
                    'spearman':.4+gain+seed*.0001,'top10_recall':.3,'best10_regret':1.,'mae':4.,'rmse':5.})
        pd.DataFrame(records).to_csv(base/'all_metrics_per_seed.csv',index=False)
        pd.DataFrame([{'phase':'random' if s<30 else 'group','seed':s,'selected_groups':'X'} for s in range(60)]).to_csv(base/'feature_selection_per_split.csv',index=False)
        result=module.analyze(False)
        zero=result[(result.unit=='ADD_GROUP_ZERO')&(result.metric=='spearman')]
        assert zero.mean_paired_delta.isna().all()
        point=result[(result.unit=='ADD_GROUP_X')&(result.metric=='spearman')]
        assert point.stable_sign.eq('not_established').all()
        decision=json.loads((base/'stage_decision.json').read_text())
        assert not decision['reduced_scope_complete'] and not decision['candidate_decisions']['TF']['confirmation_eligible']
        assert decision['candidate_decisions']['TF']['criteria_pass']['cold_cost'] is None
        module.OUT,module.DEV,module.CFG=original
    write(OUT/'analysis_contract_checks.json',{'status':'PASS_SYNTHETIC_RECORDS_ONLY','model_calls':0,
          'unidentifiable_effect_not_zero':True,'zero_variance_not_divided':True,'missing_cost_unknown_not_zero':True,
          'incomplete_audit_blocks_completion_and_confirmation':True})


if __name__=='__main__':main()
