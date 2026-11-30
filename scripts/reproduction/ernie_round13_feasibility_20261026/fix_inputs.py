"""Write the predetermined label-free inputs and bounded execution metadata."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'configs/experiments/ernie_round13_feasibility_20261026'
OUT.mkdir(exist_ok=True)
ref=json.loads((ROOT/'data/latest_20261021/reference.json').read_text(encoding='utf-8'))
seqs=[]
for base in 'ACGU':
    seq=list(ref['reference_sequence'])
    for p in ref['mutation_positions_1based']:seq[p-1]=base
    seqs.append({'id':'all_'+base,'sequence':''.join(seq)})
inputs={'positions_1based':ref['mutation_positions_1based'],'sequences':seqs,'input_order':[0,1,2,3,0,3],'gbsa_read':False}
(OUT/'synthetic_inputs.json').write_text(json.dumps(inputs,indent=2)+'\n',encoding='utf-8')
limits={'status':'AUTHORIZED_BOUNDED_TECHNICAL_ONLY','task_start_utc':'2026-10-26T02:46:09Z','task_deadline_utc':'2026-10-26T04:46:09Z','task_wall_seconds_max':7200,'gpu_phase_wall_seconds_max':900,'gpu_processes_max':1,'cpu_workers_max':2,'B_PT_forward_max':6,'B_RND_forward_max':6,'checkpoint_loads_max':1,'random_initializations_max':1,'random_seed':2026102632,'batch_size':1,'tabicl_widths':[48,114],'tabicl_contexts_max':2,'predict_per_context_max':3,'logical_views_max':48,'synthetic_rng_seed':2026102633,'train_rows':1603,'query_rows':401,'query_changes':['original','repeat','original + 0.125'],'atol':1e-5,'rtol':1e-5,'official_commit':'43bc06de1088ed03ffd7de918ad4b2c2a3346a43','checkpoint':'ERNIE-RNA_pretrain.pt','encoder_dtype':'float32','source_dir':'external/ernie_round13_feasibility_20261026/ERNIE-RNA','weight_path':'external/ernie_round13_feasibility_20261026/ERNIE-RNA_pretrain.pt','formal_development_authorized':False}
(OUT/'limits.json').write_text(json.dumps(limits,indent=2)+'\n',encoding='utf-8')
print('Fixed four sequences, order and call limits; no gbsa values read.')
