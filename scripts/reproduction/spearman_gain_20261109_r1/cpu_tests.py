"""Small CPU checks of the isolation, scoring, and budget rules."""
import numpy as np
from .protocol import OUT, paired, mix, spearman, validate_split, select_alpha, write


def rejects(call):
    try:
        call()
    except (AssertionError,ValueError):
        return
    raise AssertionError('expected_rule_to_reject')


def main():
    y=np.asarray([4.,2.,1.,3.])
    ids=np.asarray(['d','b','a','c'])
    assert np.isclose(spearman(y,y),1) and np.isclose(spearman(y,-y),-1)
    assert spearman(y,np.zeros(4)) is None
    rejects(lambda: mix((ids,y),(ids[::-1],y),.5))
    assert np.array_equal(mix((ids,y),(ids,y*2),.25),1.25*y)
    folds=[(y,ids,-2*y,y)]*3
    assert select_alpha(folds)['alpha']==1
    assert select_alpha([(y,ids,y,y)]*3)['alpha']==0
    idx=np.asarray([[0,0],[1,1],[0,1],[1,0]])
    result=paired([.2,.4],[0.,0.],idx,.05/18)
    assert np.isclose(result['low'],.2+(.3-.2)*3*.05/18)
    assert result['wins']==2 and result['low']>0
    from .delivery import weighted_rho
    w=np.array([[2,1,0,3],[1,3,2,0]])
    expected=[spearman(np.repeat(y,r),np.repeat(y[[1,2,0,3]],r)) for r in w]
    assert np.allclose(weighted_rho(y,y[[1,2,0,3]],w),expected,atol=1e-12,rtol=0)
    sources=np.asarray(['D0','D0','N','N','S','R'])
    groups=np.asarray(['AAAAA','ACAAA','AAAAA','CAAAA','ACAAA','AAAAA'])
    valid=dict(task='A_GROUP',D0=[0,1],N=[2],S=[4],test=[3],test_A=['CAAAA'],
               inner=[dict(train=[0],test=[1],seed=1)])
    validate_split(valid,sources,groups)
    rejects(lambda:validate_split(dict(valid,N=[2,3]),sources,groups))
    rejects(lambda:validate_split(dict(valid,N=[2,5]),sources,groups))
    rejects(lambda:validate_split(valid,sources,np.array(['CAAAA','ACAAA','AAAAA','CAAAA','ACAAA','AAAAA'])))
    rejects(lambda:validate_split(dict(valid,inner=[dict(train=[0],test=[3],seed=1)]),sources,groups))
    write(OUT/'CPU_RULE_TESTS_PASS.json',dict(status='PASS',tests=[
        'train_test_disjoint','R_identity_exclusion','A_GROUP_all_source_isolation','SUP_outer_label_exclusion',
        'raw_scale_and_ID_alignment','spearman_direction_and_constant_null','Bonferroni_exact_tail','alpha_tie_break']))


if __name__=='__main__':
    main()
