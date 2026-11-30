"""Read-only migration evidence: old raw-library coordinates versus the new library."""
from pathlib import Path
from collections import Counter
import ast,hashlib,json
import numpy as np
import pandas as pd
import Bio
from Bio import Align

ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def profile(seqs):
    seqs=list(seqs);assert len({len(s) for s in seqs})==1
    return {i+1:dict(Counter(c)) for i,c in enumerate(zip(*seqs)) if len(set(c))>1}

def insertion_only_mismatches(a,b):
    """Minimize fixed-base mismatches when only len(b)-len(a) insertions are allowed."""
    n,m=len(a),len(b);extra=m-n;assert extra>=0
    dp=np.full((n+1,m+1),n+m+1,dtype=int);dp[0,0]=0
    for i in range(n+1):
        for j in range(i,min(m,i+extra)+1):
            if j<m and j-i<extra:dp[i,j+1]=min(dp[i,j+1],dp[i,j])
            if i<n and j<m:
                cost=int(a[i]!='N' and b[j]!='N' and a[i]!=b[j])
                dp[i+1,j+1]=min(dp[i+1,j+1],dp[i,j]+cost)
    return int(dp[n,m])

def main():
    out=ROOT/'reports/dataset_refresh_20261021/coordinate_audit';out.mkdir(parents=True,exist_ok=True)
    oldpath=ROOT/'data/archive/retired_20261021/proxy2000_v2/fad_proxy2000_v2_full.csv'
    newpath=ROOT/'data/latest_20261021/dataset.csv'
    old=pd.read_csv(oldpath);new=pd.read_csv(newpath)
    expected=json.loads((ROOT/'data/active_dataset.json').read_text(encoding='utf-8'))['sha256']
    assert sha(newpath).upper()==expected.upper()
    raw=json.loads((out/'original_workbooks_audit.json').read_text(encoding='utf-8'))
    assert raw['union_exactly_matches_archived_canonical']
    op=profile(old.Sequence);np_=profile(new.Sequence)
    assert len(op)==13 and len(np_)==12
    mod=ast.parse((ROOT/'scripts/reproduction/new_features.py').read_text(encoding='utf-8'))
    wt=next(ast.literal_eval(n.value) for n in mod.body if isinstance(n,ast.Assign) and any(isinstance(x,ast.Name) and x.id=='WT_141' for x in n.targets))
    oldfixed=''.join('N' if i+1 in op else b for i,b in enumerate(wt))
    # Every old sequence must match the archived WT outside the 13 measured positions.
    assert all(all(s[i]==wt[i] for i in range(141) if i+1 not in op) for s in old.Sequence)
    newcons=''.join(Counter(c).most_common(1)[0][0] for c in zip(*new.Sequence))
    newfixed=''.join('N' if i+1 in np_ else b for i,b in enumerate(newcons))
    minimum=insertion_only_mismatches(oldfixed,newfixed)
    alignments=[];text=[]
    for params in [(2,-1,-5,-.5),(2,-1,-8,-1),(2,-2,-8,-1)]:
        al=Align.PairwiseAligner();al.mode='global';al.match_score,al.mismatch_score,al.open_gap_score,al.extend_gap_score=params
        solutions=al.align(wt,new.Sequence.iloc[0]);z=solutions[0];counts=z.counts()
        alignments.append({'match_mismatch_gap_open_extend':params,'optimal_alignment_count':len(solutions),'score':z.score,
                           'identities':counts.identities,'mismatches':counts.mismatches,'gaps':counts.gaps,'coordinates':z.coordinates.tolist()})
        text.append(f'Archived old WT vs new first row (new row is NOT asserted to be WT)\nParameters={params}; optimal_alignments={len(solutions)}\n{z}\n')
    (out/'alignments.txt').write_text('\n'.join(text),encoding='utf-8')
    result={'old_canonical_sha256':sha(oldpath),'new_canonical_sha256':sha(newpath),'original_workbooks':raw,
       'old_rows':len(old),'old_length':141,'old_observed_variable_positions_1based':op,
       'new_rows':len(new),'new_length':149,'new_observed_variable_positions_1based':np_,
       'new_bases_at_old_numbered_positions':{p:dict(Counter(new.Sequence.str[p-1])) for p in op},
       'new_first_triple_counts':dict(Counter(new.Sequence.str[114:117])),
       'new_positions_116_117_identical_in_every_row':bool((new.Sequence.str[115]==new.Sequence.str[116]).all()),
       'insertion_only_model':{'new_only_bases':8,'old_and_new_variable_positions_masked':'N wildcard; zero mismatch cost',
                              'minimum_remaining_invariant_mismatches':minimum,
                              'meaning':'Even allowing any eight insertions, the invariant skeleton is not identical; this is not a biological homology claim'},
       'aligner':{'biopython_version':Bio.__version__,'global':alignments,'warning':'Several optimal alignments and scoring sensitivity; do not treat one alignment as a certified coordinate mapping'},
       'conclusion':'The observed variable columns are not the original 13-column design. New data exhibit 12 variable coordinates in two regions; a hypothetical 13th designed-but-fixed position and a new WT cannot be identified from these sequences alone.',
       'effect_on_running_jobs':'No change: active sequence/window/interaction/NUPACK features already use the new 149nt sequences and 12 observed positions. Old data read only for migration evidence, never supplied to model fitting.'}
    (out/'coordinate_comparison.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'old_variable_positions':list(op),'new_variable_positions':list(np_),'new_bases_at_old_positions':result['new_bases_at_old_numbered_positions'],'minimum_invariant_mismatches_insert8':minimum,'new_first_triple_counts':result['new_first_triple_counts']},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
