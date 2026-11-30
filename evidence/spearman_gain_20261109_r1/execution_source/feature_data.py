"""Compute only the registered label-free features using the frozen fold."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time

import numpy as np

from scripts.reproduction.real_label_gain_20261109.common import ROOT, read, rows, table, write

TAG = 'spearman_gain_20261109_r1'
CFG = ROOT/'configs/experiments'/TAG
OUT = ROOT/'reports'/TAG


def structure(row):
    import nupack
    nupack.config.threads = 1
    nupack.config.cache = 0.1
    sequence, dot, partner = row
    start = time.perf_counter()
    cpu = time.process_time()
    model = nupack.Model(material='rna', celsius=30)
    matrix = nupack.pairs(strands=[sequence], model=model).to_array()
    u = matrix[67,67]
    j = 93
    distance = (matrix[j]*abs(np.arange(149)-j)).sum()/max(1-matrix[j,j],1e-10)
    valid_pairs = {'AU','UA','GC','CG','GU','UG'}
    compatible = all(sequence[i]+sequence[k] in valid_pairs for i,k in enumerate(partner) if k>i)
    probability = float(nupack.structure_probability(strands=[sequence],structure=dot,model=model)) if compatible else 0.
    return [probability,float(u),float(distance)],dict(
        pair_calls=1,structure_probability_calls=int(compatible),wall_seconds=time.perf_counter()-start,
        CPU_seconds=time.process_time()-cpu)


def main():
    import nupack
    plan = read(CFG/'protocol.json')
    identity = Path(plan['identity_root'])
    cache = identity/plan['warm_cache_d0_source']
    reference_source = identity/plan['reference_fold_source']
    data = rows(CFG/'row_identity.csv')
    sequences = [r['Sequence'] for r in data]
    ref = plan['reference']['reference_sequence']
    validation = read(reference_source)
    assert len(validation['reference_structure']) == 149
    assert validation['data_sha256'].lower() == plan['input_sha256']['D0']
    assert validation['nupack_version'] == nupack.__version__ and validation['celsius']==30
    partner = validation['reference_partner_0based_self_if_unpaired']
    assert len(partner) == 149 and all(partner[partner[i]]==i for i in range(149))
    start = time.perf_counter()
    names = list(plan['features'].values())
    values = np.empty((len(data),len(names)),np.float32)
    values[:,0] = [s[117]=='G' and s[134]=='G' for s in sequences]
    values[:,4] = [all(s[j-1]!=ref[j-1] for j in (118,136,138)) for s in sequences]
    np.savez_compressed(OUT/'sequence_features.npz',candidate_id=[r['candidate_id'] for r in data],
                        feature_ids=[names[0],names[4]],extra=values[:,[0,4]])
    with np.load(cache) as old:
        assert old['candidate_id'].tolist() == [r['candidate_id'] for r in data[:2004]]
        ids = old['feature_ids'].tolist()
        values[:2004,1:4] = old['extra'][:,[ids.index(n) for n in names[1:4]]]
        assert np.array_equal(old['codes'], np.asarray([['ACGU'.index(s[i-1]) for i in plan['positions']]
                                                       for s in sequences[:2004]]))
        assert np.array_equal(values[:2004,0],old['extra'][:,ids.index(names[0])])
        assert np.array_equal(values[:2004,4],old['extra'][:,ids.index(names[4])])
    counts = []
    tasks = [(s, validation['reference_structure'], partner) for s in sequences[2004:]]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for i,(x,cost) in enumerate(pool.map(structure,tasks,chunksize=1),2004):
            values[i,1:4] = x
            counts.append(dict(candidate_id=data[i]['candidate_id'],**cost))
    assert np.isfinite(values).all()
    np.savez_compressed(OUT/'feature_values.npz',candidate_id=[r['candidate_id'] for r in data],
                        feature_ids=names,extra=values)
    table(OUT/'feature_costs.csv',counts)
    write(OUT/'feature_generation.json',dict(status='COMPLETE',features=names,rows=len(data),
          D0_reused_rows=2004,new_rows=len(counts),wall_seconds=time.perf_counter()-start,
          CPU_seconds=sum(r['CPU_seconds'] for r in counts),pairs=sum(r['pair_calls'] for r in counts),
          probability=sum(r['structure_probability_calls'] for r in counts),workers=4,
          nupack_version=nupack.__version__,material='rna',celsius=30,temperature_status='provisional',
          reference_sequence=ref,reference_structure=validation['reference_structure'],
          definitions={
            names[0]:'118 and 135 both G',
            names[1]:'probability of the fixed reference MFE structure; incompatible pairs give exact zero',
            names[2]:'NUPACK p_ii at position 68',
            names[3]:'sum of p_94,j times |94-j| divided by max(1-p_94,94,1e-10)',
            names[4]:'all 118,136,138 differ from the current reference',
          },frozen_D0_cache=str(cache),reference_source=str(reference_source)))


if __name__=='__main__':
    main()
