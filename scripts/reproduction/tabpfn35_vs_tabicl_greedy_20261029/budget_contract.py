"""Derive the effective matrix from its actual context and query schedule."""
def derive(schedule,prepared):
    stages={}
    for spec in schedule:
        row=stages.setdefault(spec['stage'],{'contexts':0,'predicts':0,'views':0});row['contexts']+=1;row['predicts']+=len(spec['predict_kinds']);row['views']+=8*len(spec['predict_kinds'])
    total={k:sum(v[k] for v in stages.values()) for k in ['contexts','predicts','views']}
    assert total=={'contexts':prepared['valid_contexts'],'predicts':prepared['valid_predicts'],'views':prepared['valid_views']}
    reserve=prepared['technical_replacement_reserve'];caps={k:total[k]+reserve[k] for k in total}
    assert caps==prepared['attempt_caps']
    return {'effective':total,'stages':stages,'technical_replacement_reserve':reserve,'attempt_caps':caps,'main_batch_outputs':prepared['main_batch_outputs'],'main_final_arm_outputs':prepared['main_final_arm_outputs'],'main_native_holdout_rows':prepared['main_native_holdout_rows'],'final_2x2_cells':prepared['final_2x2_cells']}
def validate_completed(expected,ledger,physical):
    good=[p for p in physical if p['return_code']==0];bad=[p for p in physical if p['return_code']!=0]
    assert len(good)==expected['effective']['contexts']
    assert sum(p['expected_predicts'] for p in good)==expected['effective']['predicts']
    assert len(bad)<=2 and all(p['stage']=='synthetic' for p in bad)
    for key,kind in [('contexts_attempted','contexts'),('predicts_attempted','predicts'),('logical_views_charged','views')]:assert ledger[key]<=expected['attempt_caps'][kind]
    for p in good:
        assert p['calls']['contexts_completed']==1 and p['calls']['predicts_completed']==p['expected_predicts'] and p['calls']['logical_views_completed']==8*p['expected_predicts']
    for key in ['contexts_attempted','contexts_returned','contexts_completed','predicts_attempted','predicts_returned','predicts_completed','logical_views_charged','logical_views_returned','logical_views_completed']:
        assert ledger[key]==sum(p['calls'][key] for p in physical)
