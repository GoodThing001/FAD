"""CPU checks for label isolation, one-shot reveal and frozen selection decisions."""
import json
from pathlib import Path
import sys
from contextlib import contextmanager
import uuid
import time
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.reproduction.one_shot_1000_predict_gain_v2_20261031.common import ROOT,CFG,OUT,read,encoded,derived,BatchOracle
from scripts.reproduction.one_shot_1000_predict_gain_v2_20261031.geometry import Coverage,hamming,nearest,rank_weights,risk_inputs
from scripts.reproduction.one_shot_1000_predict_gain_v2_20261031.acquisition import Visible,error_risk,sensitivity
from scripts.reproduction.one_shot_1000_predict_gain_v2_20261031.decisions import development_choice,confirmation_choice
from scripts.reproduction.one_shot_1000_predict_gain_v2_20261031.delivery import uniform_q

@contextmanager
def fixture():
    folder=ROOT/'evidence'/('pgv2_cpu_'+uuid.uuid4().hex[:8]);folder.mkdir(exist_ok=False)
    yield str(folder)

def slow_select(candidates,reference,known,budget,weights,initial=()):
    chosen=list(initial)
    for _ in range(budget):
        best=None
        for candidate in range(len(candidates)):
            if candidate in chosen:continue
            centers=np.r_[known,candidates[chosen+[candidate]]]
            cost=sum(int(weights[i])*min(sum(a!=b for a,b in zip(row,center)) for center in centers)**2 for i,row in enumerate(reference))
            if best is None or (cost,candidate)<best:best=(cost,candidate)
        chosen.append(best[1])
    return chosen

class FakeLedger:
    def charge(self,*args):pass

class FakeRuntime:
    def __init__(self):self.calls=[];self.ledger=FakeLedger()
    def fit(self,codes,labels,ids,seed,folder):
        folder.mkdir(parents=True,exist_ok=False)
        self.calls.append((codes.copy(),labels.copy(),ids.copy(),seed))
        center=float(np.mean(labels))
        class Context:
            def predict(self,query,query_ids,name):return center+query.sum(axis=1)*.01
        return Context()

class Checks(unittest.TestCase):
    def test_01_exact_greedy_matches_independent_exhaustive(self):
        rng=np.random.default_rng(42);candidate=np.unique(rng.integers(0,4,(24,12),dtype=np.uint8),axis=0);reference=rng.integers(0,4,(19,12),dtype=np.uint8);known=rng.integers(0,4,(4,12),dtype=np.uint8)
        for weights in [np.ones(19,dtype=np.int64),np.arange(1,20,dtype=np.int64)]:
            actual,_=Coverage(candidate,reference,known).select(8,weights)
            self.assertEqual(actual.tolist(),slow_select(candidate,reference,known,8,weights))
    def test_02_forced_family_exact_rule_continuation(self):
        rng=np.random.default_rng(3);candidate=np.unique(rng.integers(0,4,(15,12),dtype=np.uint8),axis=0);reference=candidate;known=candidate[:2];weights=np.arange(1,len(reference)+1)
        actual,_=Coverage(candidate,reference,known).select(5,weights,initial=[3,8])
        self.assertEqual(actual.tolist(),slow_select(candidate,reference,known,5,weights,initial=[3,8]))
    def test_03_zero_gain_ties_follow_code_order(self):
        candidate=encoded(['A'*12,'A'*11+'C','A'*11+'G']);known=candidate.copy()
        selected,_=Coverage(candidate,candidate,known).select(3,np.ones(3,dtype=np.int64))
        self.assertEqual(selected.tolist(),[0,1,2])
    def test_04_rank_weights_average_ties_and_constant(self):
        self.assertEqual(rank_weights([4,4,4])[0].tolist(),[1,1,1])
        numer,den=rank_weights([1,2,2,4]);self.assertEqual(den,6);self.assertEqual(numer.tolist(),[6,9,9,12])
        numer,den=rank_weights([1,1,2,3,3]);self.assertEqual(den,6);self.assertEqual(numer.tolist(),[6,6,9,12,12])
    def test_05_visible_has_no_H_or_U_labels(self):
        self.assertEqual(set(Visible.__dataclass_fields__),{'known_codes','known_labels','known_ids','candidate_codes','candidate_ids','reference_codes','reference_ids'})
    def test_06_partial_or_invalid_batch_never_reveals(self):
        with fixture() as tmp:
            p=Path(tmp)/'submission.json';oracle=BatchOracle(np.arange(10,dtype=float),[3,4,5])
            for selected in [[3],[3,3],[3,7]]:
                with self.assertRaises(AssertionError):oracle.reveal(selected,2,p)
                self.assertFalse(p.exists())
            value=oracle.reveal([4,3],2,p);self.assertTrue(p.exists());self.assertEqual(value.tolist(),[4.,3.])
    def test_07_exact_splits_and_nested_prefix(self):
        z=np.load(OUT/'D0_inputs.npz');keys=z['codes'];seen=set()
        for item in read(CFG/'shared_splits.json').values():
            h=set(item['H']);identity=tuple(sorted(h));self.assertNotIn(identity,seen);seen.add(identity);previous=set()
            for size in ['200','400','800']:
                level=item['levels'][size];l=set(level['L']);u=set(level['U'])
                self.assertFalse(l&u or l&h or u&h);self.assertEqual(len(l|u|h),2004);self.assertTrue(previous<=l);self.assertGreaterEqual(len(u),level['budget']);previous=l
                if item['phase']=='group':self.assertFalse({keys[i][:5] for i in l|u}&{keys[i][:5] for i in h})
    def test_08_OOF_risk_metadata_excludes_validation(self):
        rng=np.random.default_rng(2);known=rng.integers(0,4,(30,12),dtype=np.uint8);candidate=rng.integers(0,4,(8,12),dtype=np.uint8)
        view=Visible(known,np.arange(30,dtype=float),np.array([f'L{i:02d}' for i in range(30)]),candidate,np.array([f'U{i}' for i in range(8)]),candidate,np.array([f'U{i}' for i in range(8)]))
        with fixture() as tmp:
            runtime=FakeRuntime();initial=runtime.fit(known,view.known_labels,view.known_ids,1,Path(tmp)/'initial')
            risk=error_risk(runtime,view,12,30,initial,Path(tmp)/'risk');self.assertEqual(len(risk),8)
            folds=read(Path(tmp)/'risk/OOF_folds.json');record=np.load(Path(tmp)/'risk/error_risk.npz')
            for spec,call in zip(folds,runtime.calls[1:]):
                train=np.array(spec['train_local_to_L']);test=np.array(spec['validation_local_to_L'])
                self.assertFalse(set(train)&set(test));np.testing.assert_array_equal(call[1],view.known_labels[train])
                np.testing.assert_array_equal(record['OOF_features'][test,49],nearest(known[test],known[train]))
    def test_09_V_is_subset_variance_not_native_views(self):
        known=np.tile(np.arange(12,dtype=np.uint8)%4,(30,1));query=known[:4]
        view=Visible(known,np.arange(30,dtype=float),np.array([f'L{i:02d}' for i in range(30)]),query,np.array(['U1','U2','U3','U4']),query,np.array(['U1','U2','U3','U4']))
        with fixture() as tmp:
            runtime=FakeRuntime();risk=sensitivity(runtime,view,42,30,Path(tmp)/'V')
            self.assertEqual(len(runtime.calls),8);self.assertTrue(all(len(c[1])==24 for c in runtime.calls));self.assertTrue(np.all(risk>0))
    def test_10_risk_features_use_visible_backgrounds(self):
        known=encoded(['A'*12]);query=encoded(['C'*12]);matrix=risk_inputs(query,known,[3.])
        self.assertEqual(matrix.shape,(1,52));self.assertEqual(matrix[0,49],12);self.assertEqual(matrix[0,50:].tolist(),[0,0])
    def development_rows(self,gain):
        return [{'phase':p,'seed':i,'initial_size':400,'method':m,'spearman':.4+(gain if m=='G' else 0)} for p in ['random','group'] for i in range(30) for m in ['R','G','D','V','E']]
    def test_11_G_can_win_and_is_not_duplicated(self):
        decision=development_choice(self.development_rows(.01));self.assertEqual(decision['selected_S'],'G');self.assertEqual(decision['confirmation_methods'],['G','R'])
    def test_12_no_development_candidate_falls_back(self):
        decision=development_choice(self.development_rows(0));self.assertIsNone(decision['selected_S']);self.assertEqual(decision['confirmation_methods'],['R','G'])
    def test_13_confirmation_failure_always_adopts_R(self):
        records=[{'phase':p,'seed':i,'initial_size':n,'method':m,'spearman':.4,'mae':4.,'rmse':5.} for p in ['random','group'] for i in range(100) for n in [200,400,800] for m in ['S','R','G']]
        decision=confirmation_choice(records,'S');self.assertFalse(decision['confirmation_passed']);self.assertEqual(decision['adopted_method'],'R')
    def test_14_both_superiority_and_noninferiority_required(self):
        records=[{'phase':p,'seed':i,'initial_size':n,'method':m,'spearman':.4+(.01 if m=='S' and p=='group' else -.02 if m=='S' else 0),'mae':4.,'rmse':5.} for p in ['random','group'] for i in range(100) for n in [200,400,800] for m in ['S','R','G']]
        self.assertFalse(confirmation_choice(records,'S')['confirmation_passed'])
    def test_15_uniform_fallback_is_Q_not_P2(self):
        excluded={'A'*12,'C'*12};one=uniform_q(100,excluded,42);two=uniform_q(100,excluded,42)
        self.assertEqual(one,two);self.assertEqual(len(set(one)),100);self.assertFalse(set(one)&excluded);self.assertTrue(all(set(k)<=set('ACGU') and len(k)==12 for k in one))
        tiny_p2={'A'*11+'C'};self.assertTrue(set(one)-tiny_p2)
    def test_16_original_R_is_not_training_or_family(self):
        r=set(read(ROOT/'reports/one_shot_1000_design_v1_20261030/R100_frozen.json')['draw_order'])
        from scripts.reproduction.one_shot_1000_predict_gain_v2_20261031.common import rows
        family={v['code'] for v in rows(ROOT/'reports/one_shot_1000_design_v1_20261030/coverage_families.csv')}
        self.assertEqual(len(r),100);self.assertEqual(len(family),174);self.assertFalse(r&family)
    def test_17_development_exact_tie_prefers_D(self):
        records=self.development_rows(.01)
        for row in records:
            if row['method']=='D':row['spearman']+=.01
        self.assertEqual(development_choice(records)['selected_S'],'D')

if __name__=='__main__':
    start=time.perf_counter();cpu=time.process_time();suite=unittest.defaultTestLoader.loadTestsFromTestCase(Checks);result=unittest.TextTestRunner(verbosity=2).run(suite)
    record={'status':'PASS_CPU_RULES' if result.wasSuccessful() else 'FAIL_CPU_RULES','tests':result.testsRun,'failures':len(result.failures),'errors':len(result.errors),
            'wall_seconds':time.perf_counter()-start,'CPU_seconds':time.process_time()-cpu,'model_imports':[n for n in ['torch','tabicl'] if n in sys.modules]}
    from scripts.reproduction.one_shot_1000_predict_gain_v2_20261031.common import write,EVIDENCE
    write(EVIDENCE/('CPU_RULE_TESTS_'+str(time.time_ns())+'.json'),record)
    latest=EVIDENCE/'CPU_RULE_TESTS.json'
    if latest.exists():
        previous=read(latest)
        if previous!=record:write(EVIDENCE/('CPU_RULE_TESTS_previous_'+str(time.time_ns())+'.json'),previous)
    write(latest,record);print(json.dumps(record));raise SystemExit(0 if result.wasSuccessful() else 1)
