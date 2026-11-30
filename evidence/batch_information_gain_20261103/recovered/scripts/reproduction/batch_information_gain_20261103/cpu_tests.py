"""CPU failures covering covariance updates, batch choices, leakage and gates."""
import io
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from . import common,entrypoint
from .common import ROOT,CFG,OUT,read,write,table,data,code_array,validate_split
from .acquisition import ivr,lcmd,represent
from .statistics import interval,confirmation
from .generation import make_rows


class Rules(unittest.TestCase):
    def test_ivr_matches_direct_inverse_at_every_choice(self):
        rng=np.random.default_rng(22);L=rng.normal(size=(8,6));U=rng.normal(size=(22,6));R=rng.normal(size=(14,6))
        C=np.linalg.inv(np.eye(6)+L.T@L/.1)
        selected,trace=ivr(U,R,C,12);remaining=list(range(len(U)));chosen=[]
        for step in range(12):
            train=np.r_[L,U[chosen]] if chosen else L
            direct=np.linalg.inv(np.eye(6)+train.T@train/.1);cross=R@direct@U.T
            scores=np.mean(cross**2,axis=0)/(.1+np.einsum('ij,ij->i',U@direct,U))
            expected=max(remaining,key=lambda i:scores[i]);self.assertEqual(selected[step],expected)
            self.assertAlmostEqual(trace[step]['gain'],scores[expected],places=10)
            remaining.remove(expected);chosen.append(expected)

    def test_lcmd_largest_cluster_mass_not_single_farthest(self):
        L=np.array([[0.],[10.]]);U=np.array([[3.],[3.1],[3.2],[14.]])
        selected,trace=lcmd(L,U,np.eye(1),4)
        self.assertEqual(selected[0],2);self.assertEqual(len(set(selected)),4)
        centers=L.copy();remaining=list(range(4))
        for actual in selected:
            distances=((U[:,None]-centers[None])**2).sum(2);nearest=distances.argmin(1)
            mass=np.bincount(nearest[remaining],weights=distances[remaining,nearest[remaining]],minlength=len(centers))
            options=[i for i in remaining if nearest[i]==mass.argmax()]
            self.assertEqual(actual,max(options,key=lambda i:distances[i,nearest[i]]))
            centers=np.r_[centers,U[actual:actual+1]];remaining.remove(actual)

    def test_representation_excludes_outcome_arguments_for_U_H(self):
        import inspect
        parameters=inspect.signature(represent).parameters
        self.assertNotIn('pool_labels',parameters);self.assertNotIn('holdout',parameters)
        codes=code_array(np.arange(50));p=np.arange(50)/100
        L,U,R,C=represent(codes[:15],codes[15:],codes[15:],p[:15],p[15:],p[15:],np.arange(15),44)
        self.assertTrue(np.isfinite(U).all());self.assertTrue(np.all(np.linalg.eigvalsh(C)>0))
        self.assertTrue(np.allclose(C,np.linalg.inv(np.eye(C.shape[0])+L.T@L/.1)))

    def test_all_choices_commit_before_oracle_and_poison_invariance(self):
        frame,keys,truth,digest=data();spec=read(CFG/'shared_splits.json')[0]
        allowed=set(spec['L']);gate={'committed':False}
        class Labels(np.ndarray):
            def __getitem__(self,index):
                if isinstance(index,(list,np.ndarray)) and not gate['committed']:
                    assert set(map(int,index))<=allowed,'U_OR_H_TRUTH_BEFORE_COMMIT'
                return super().__getitem__(index)
        class FakeContext:
            def __init__(self,labels):self.offset=float(np.mean(labels))*.001
            def predict(self,codes,ids,name):return np.asarray(codes).sum(1)+self.offset
        class FakeRuntime:
            ledger=type('Ledger',(),{'tick':lambda self:None})()
            def fit(self,codes,labels,ids,seed,folder):
                folder.mkdir(parents=True);return FakeContext(labels)
        actual_write=entrypoint.write
        def guarded_write(path,value):
            if path.name=='committed_batches.json':gate['committed']=True
            actual_write(path,value)
        selections=[]
        for variant in range(2):
            gate['committed']=False;y=truth.copy()
            if variant:y[spec['U']+spec['H']]=y[spec['U']+spec['H']][::-1]*100+99
            y=y.view(Labels);folder=FIXTURE/f'poison_{variant}'
            with patch.object(entrypoint,'OUT',folder),patch.object(entrypoint,'write',guarded_write):
                records=[];entrypoint.cell(FakeRuntime(),spec,['v2_R','IVR','LCMD','greedy'],frame,keys,y,records)
            cell_folder=folder/spec['stage']/spec['phase']/str(spec['seed'])
            batch=read(cell_folder/'committed_batches.json');selections.append(batch['methods'])
            self.assertTrue(all(len(v)==len(set(v))==900 and set(v)<=set(spec['U']) for v in batch['methods'].values()))
            self.assertLessEqual(batch['committed_unix'],read(cell_folder/'oracle_reveal.json')['reveal_unix'])
        self.assertEqual(selections[0],selections[1])

    def test_failed_attempt_charged_and_limit_rejected(self):
        base=FIXTURE/'ledger';cfg=base/'config';out=base/'out';cfg.mkdir(parents=True);out.mkdir()
        write(cfg/'frozen_plan.json',{'model_process_wall_seconds':10,'created_unix':time.time(),'numeric_cutoff_seconds':100,
                                    'limits':{'predicts_attempted':1}})
        with patch.object(common,'CFG',cfg),patch.object(common,'OUT',out):
            ledger=common.Ledger();ledger.charge('predicts_attempted')
            self.assertEqual(ledger.values['predicts_completed'],0)
            with self.assertRaises(AssertionError):ledger.charge('predicts_attempted')
            self.assertEqual(read(out/'call_ledger.json')['predicts_attempted'],1)
            with self.assertRaises(AssertionError):common.Ledger()

    def test_split_overlap_rejected(self):
        s=dict(read(CFG/'shared_splits.json')[0]);s['H']=s['H']+[s['L'][0]]
        with self.assertRaises(AssertionError):validate_split(s)

    def test_metric_direction_and_gate(self):
        result=interval([-.1,-.2,-.3],7,higher_better=False)
        self.assertEqual(result['better'],3)
        records=[]
        for phase in ['group','random']:
            for seed in range(100):
                for method,score in [('initial',.3),('v2_R',.4),('IVR',.406 if phase=='group' else .402),('greedy',.399)]:
                    records.append({'stage':'confirmation','phase':phase,'seed':seed,'method':method,'spearman':score,'mae':4.,'rmse':5.,'learning_increment':score-.3})
        self.assertTrue(confirmation(records,'IVR')['promote'])
        for r in records:
            if r['method']=='IVR' and r['phase']=='group':r['spearman']=.404
        self.assertFalse(confirmation(records,'IVR')['promote'])

    def test_export_keeps_R_and_empty_real_labels(self):
        frame,keys,y,digest=data();reference=read(ROOT/'data/latest_20261021/reference.json')['reference_sequence']
        r=common.rows(ROOT/'reports/one_shot_1000_predict_gain_v2_20261031/main/candidates_1000.csv')[:100]
        exclude=set(map(int,keys))|{common.number(x['code']) for x in r}
        selected=[k for k in range(10000) if k not in exclude][:900]
        predictions={k:-50. for k in selected+list({common.number(x['code']) for x in r})}
        result=make_rows(selected,r,reference,predictions,'IVR')
        self.assertEqual([(x['candidate_id'],x['Sequence']) for x in result[:100]],[(x['candidate_id'],x['Sequence']) for x in r])
        self.assertTrue(all(x['gbsa']=='' and x['protocol_id']=='PENDING_PROTOCOL' for x in result))


def execute(output):
    global FIXTURE
    FIXTURE=output.parent/'CPU_fixture';FIXTURE.mkdir(exist_ok=False)
    start,cpu=time.time(),time.process_time()
    result=unittest.TextTestRunner(stream=sys.stdout,verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Rules))
    receipt={'success':result.wasSuccessful(),'tests':result.testsRun,'failures':len(result.failures),'errors':len(result.errors),
             'model_calls':0,'CPU_seconds':time.process_time()-cpu,'wall_seconds':time.time()-start,'fixture_root':str(FIXTURE)}
    write(output.parent/'CPU_test_receipt.json',receipt)
    if result.wasSuccessful():write(OUT/'CPU_RULE_TESTS_PASS.json',receipt)
    table(output,[receipt])
    return 0 if result.wasSuccessful() else 1
