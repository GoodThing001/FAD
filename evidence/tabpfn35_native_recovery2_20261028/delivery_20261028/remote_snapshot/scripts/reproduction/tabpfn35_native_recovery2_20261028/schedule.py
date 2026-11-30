from .common import ROOT,CFG,OUT,read,write

def create():
    p=read(CFG/'frozen_plan.json');splits=read(CFG/'shared_outer_splits.json');actions={};order=[]
    def add(name,stage,flow,seed=0,phase='synthetic',rows=401):
        if stage=='synthetic':
            import numpy as np
            model_seed=int(np.random.SeedSequence([202610281800,202610281804]).generate_state(1,dtype=np.uint32)[0])
        else:model_seed=next(s['model_uint32'] for s in splits if s['seed']==seed)
        actions[name]={'id':name,'stage':stage,'flow':flow,'seed':seed,'phase':phase,'query_rows':rows,'model_uint32':model_seed};order.append(name)
    for flow in ['T','P','C']:add('synthetic_'+flow,'synthetic',flow)
    all_seeds=p['random_seeds']+p['group_seeds'];priority=p['first_main_admission_seeds'];seeds=priority+[seed for seed in all_seeds if seed not in priority]
    for seed in seeds:
        phase='random' if seed in p['random_seeds'] else 'group';offset=all_seeds.index(seed)%3;flows=['T','P','C'];flows=flows[offset:]+flows[:offset]
        for flow in flows:add(f'main_{phase}_{seed}_{flow}','main',flow,seed,phase)
    for seed in p['repeats']:
        phase='random' if seed in p['random_seeds'] else 'group'
        for flow in ['T','P','C']:add(f'repeat_{phase}_{seed}_{flow}','repeat',flow,seed,phase)
    for seed in p['cold_timing_seeds']:
        for flow in ['T','P','C']:
            for rows in [1,401]:add(f'cold_random_{seed}_{flow}_{rows}','cold',flow,seed,'random',rows)
    assert len(actions)==219 and sum(3 if v['stage']=='synthetic' else 1 for v in actions.values())==225
    write(OUT/'action_schedule.json',actions);write(OUT/'execution_order.json',[key for key in order if key!='synthetic_T'])
