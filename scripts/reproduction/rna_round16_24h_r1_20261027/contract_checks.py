"""Array-only checks of checkpoint, exact inheritance and training-only selection."""
import json,tempfile,time
from pathlib import Path
import numpy as np
import pandas as pd
from . import formal_fixed as f


class ArrayRuntime:
    def run(self,x,y,train,test,seed,save=None,context_done=None,predict_start=None):
        assert not set(train)&set(test)
        if context_done:context_done()
        if predict_start:predict_start()
        pred=x[test]@np.arange(1,x.shape[1]+1)/x.shape[1]
        return pred,np.tile(pred,(8,1)),{'context_seconds':None,'prediction_seconds':None,'views':8,'implementation':'pure array formula; no model fit'}


def main():
    original=f.DEV;rng=np.random.default_rng(160016)
    from . import native_adapter
    original_adapt=native_adapter.adapt
    def array_adapt(runtime,frame,P,train,test,seed,phase,folder,plan):
        prediction=P[test]@np.arange(1,49)/48
        return prediction,np.tile(prediction,(8,1)),{'implementation':'pure array formula; no native fit','views':8}
    native_adapter.adapt=array_adapt
    with tempfile.TemporaryDirectory(prefix='round16_contract_',dir=f.OUT) as temp:
        folder=Path(temp).resolve();assert f.OUT.resolve() in folder.parents;f.DEV=folder
        codes=rng.integers(0,4,(40,12));P=np.eye(4,dtype=np.float32)[codes].reshape(40,48)
        seq=[]
        for row in codes:
            s=list('A'*149)
            for p,c in zip([115,116,117,118,119,133,134,135,136,137,138,139],row):s[p-1]='ACGU'[c]
            seq.append(''.join(s))
        frame=pd.DataFrame({'candidate_id':['s'+str(i) for i in range(40)],'Sequence':seq,'gbsa':rng.standard_normal(40)})
        feature={'feature_ids':np.array(['constant','variable']),'P':P,'extra':np.column_stack([np.ones(40),codes.sum(1)]),'codes':codes}
        names=[f'pos{p}_{b}' for p in [115,116,117,118,119,133,134,135,136,137,138,139] for b in 'ACGU']
        groups={'P_columns':names,'minimum_groups':{'G0':['constant'],'G1':['variable']}}
        recipes=[{'recipe_id':'T0','feature_ids':'|'.join(names),'identical_recipe':''},
                 {'recipe_id':'constant','feature_ids':'|'.join(names+['constant']),'identical_recipe':''},
                 {'recipe_id':'variable','feature_ids':'|'.join(names+['variable']),'identical_recipe':''},
                 {'recipe_id':'alias_recipe','feature_ids':'|'.join(names+['variable']),'identical_recipe':'variable'}]
        plan={'audit_seeds':[],'timing_seeds':[],'deadline_unix':time.time()+60,'model_phase_deadline_unix':time.time()+60,'native_adaptation_status':'ARRAY_CONTRACT_ONLY'}
        unit=f.SeedRun(171001,'random',frame,feature,recipes,groups,ArrayRuntime(),plan,0);unit.run()
        import sqlite3
        db=sqlite3.connect(folder/'seeds/171001/predictions.sqlite')
        status=db.execute("SELECT state FROM units WHERE unit='constant'").fetchone()[0]
        assert status=='INHERITED_IDENTICAL_PIPELINE'
        assert db.execute("SELECT state FROM units WHERE unit='variable'").fetchone()[0]=='COMPLETE'
        assert db.execute('SELECT COUNT(*) FROM units').fetchone()[0]==len(recipes)+2*3+2
        choice=json.loads((folder/'seeds/171001/feature_selection.json').read_text())
        assert len(choice['selected_groups'])<=3 and not choice['outer_test_used_for_selection']
        assert choice['group_inner_deltas']['G0']==[0.,0.]
        db.close()
        g=np.array([s[114:119] for s in seq]);tr,te=f.split(np.arange(40),g,173001,'group')
        assert not set(g[tr])&set(g[te])
    f.DEV=original
    native_adapter.adapt=original_adapt
    f.write(f.OUT/'formal_contract_checks.json',{'status':'PASS_ARRAY_EXECUTION_CONTRACTS_NO_MODEL_CALLS',
        'constant_inheritance_only_after_exact_filtered_train_and_query_equality':True,
        'nonconstant_column_not_inherited':True,'explicit_identical_recipe_preserved':True,
        'sqlite_per_unit_commits_and_full_row_inventory':True,'two_train_only_inner_splits':True,
        'group_disjoint_logic':True,'model_loads':0,'model_fits':0,'model_predictions':0})


if __name__=='__main__':main()
