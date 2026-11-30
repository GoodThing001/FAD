"""Freeze identities, paired partitions and the experiment's bounded work."""
import re
import time

import numpy as np
from sklearn.model_selection import train_test_split

from scripts.reproduction.spearman_pb_localrank_20261109_r1.protocol import (
    FINAL_SEED, make_split,
)
from scripts.reproduction.spearman_relations_20261109_r1.protocol import (
    ROOT, INPUTS, POSITIONS, _input_records, load_data, read, write,
)

TAG = 'spearman_sequence_research_20261109_r1'
CFG = ROOT / 'configs/experiments' / TAG
OUT = ROOT / 'reports' / TAG
ASSETS = ROOT / 'external' / TAG
TASKS = ('OLD', 'NEW', 'A_GROUP')
CANDIDATES = ('K_SITE', 'S_FROZEN', 'S_TUNE', 'S_RANK')
ARMS = ('P_B', 'K_SHARED', 'K_SITE', 'S_FROZEN', 'S_TUNE', 'S_RANK', 'S_RANDOM')
STARTS = dict(development=(61109001, 61209001, 61309001),
              confirmation=(62109001, 62209001, 62309001))
RFM_REVISION = '5fca714bd82815c65a83d12d008a7b217ae57224'
EPIK_REVISION = '08b5755779b27f307a0ed5ee5c2a1e9c4beb71ad'
CAPS = dict(pfn_context=94, pfn_predict=98, pfn_view=784, kernel_fit=188,
            kernel_step=37240, rna_stage=752, rna_epoch=22336,
            rna_validation=11168, outer_predict=686)


def seed_for(seed, stream):
    return int(np.random.SeedSequence([seed, FINAL_SEED, stream]).generate_state(1)[0])


def add_inner(spec, groups):
    train = np.asarray(spec['train'])
    seed = seed_for(spec['seed'], 1)
    if spec['task'] == 'A_GROUP':
        labels = np.unique(groups[train])
        _, held = train_test_split(labels, test_size=.2, random_state=seed)
        selected = np.isin(groups[train], held)
        f, v = train[~selected], train[selected]
        assert not set(groups[f]) & set(groups[v])
    else:
        f, v = train_test_split(train, test_size=.2, random_state=seed)
    assert len(v) > 1 and set(f) | set(v) == set(train) and not set(f) & set(v)
    spec['F'] = sorted(f.tolist())
    spec['V'] = sorted(v.tolist())
    return spec


def prepare(started):
    assert not (CFG / 'frozen_plan.json').exists(), 'Frozen plan already exists'
    prior = read(ROOT/'configs/experiments/spearman_pb_localrank_20261109_r1/frozen_plan.json')
    _, reference, hashes = _input_records()
    frame, _ = load_data()
    sources, groups = frame.source.to_numpy(), frame.A.to_numpy()
    reserved = {i for phase, starts in STARTS.items() for start in starts
                for i in range(start, start + (30 if phase == 'development' else 100))}
    checked = 0
    for file in (ROOT/'configs/experiments').rglob('*'):
        if CFG in file.parents or file.suffix not in ('.json', '.csv', '.md', '.txt') or not file.is_file():
            continue
        occupied = {int(v) for v in re.findall(r'(?<!\d)6[12][123]09\d{3}(?!\d)',
                                               file.read_text(encoding='utf-8-sig'))}
        assert not reserved & occupied, f'Occupied seeds in {file}'
        checked += 1
    phases = {}
    for phase, starts in STARTS.items():
        count = 30 if phase == 'development' else 100
        phases[phase] = [add_inner(dict(make_split(task, seed, sources, groups), phase=phase), groups)
                         for task, start in zip(TASKS, starts) for seed in range(start, start+count)]
    phases['repeat'] = [dict(s, phase='repeat') for s in phases['development'] if s['seed'] in STARTS['development']]
    max_query = max(len(s['test']) for specs in phases.values() for s in specs)
    query_sizes = [401, 535, max(668, max_query)]
    plan = dict(task=TAG, dataset_id='fad_latest_20261021', sources={'D0':2004,'N':900},
                inputs=INPUTS, input_sha256=hashes, reference=reference, positions=list(POSITIONS),
                arms=list(ARMS), candidates=list(CANDIDATES), model_seed=FINAL_SEED,
                TabPFN=prior['TabPFN'], identity_root=prior['identity_root'],
                rfm_revision=RFM_REVISION, epik_revision=EPIK_REVISION,
                model_stage_seconds=86400, active_wall_seconds=129600, started_unix=started,
                deadline_unix=started+129600, reserve_seconds=1800, safety_multiplier=1.25,
                query_sizes=query_sizes, synthetic_training_rows=max(len(s['train'])
                    for specs in phases.values() for s in specs), seed_occupancy_files=checked,
                caps=CAPS, batch_size=32, rna_epoch_cap=30, rna_patience=5, synthetic_epoch_cap=2,
                kernel_steps=200, synthetic_kernel_steps=20, bootstrap_draws=20000,
                cluster_draws=2000, bootstrap_seed=2026110917, min_old_delta=.01,
                old_win_fraction=.6, protection_sp=-.01, protection_recall=-.01, protection_regret=.5,
                confirmation_rule='unique qualified candidate, shared cumulative time caps',
                R_labels_read=False, S_labels_read=False)
    write(CFG/'splits.json', phases)
    write(CFG/'frozen_plan.json', plan)
    write(CFG/'execute.json', dict(name=TAG, dataset_id=plan['dataset_id'],
        entrypoint=f'scripts/reproduction/{TAG}/driver.py',
        arguments={'data':INPUTS['D0']},
        acceptance=dict(expect_marker='DONE', expect_exit_code=0, expected_rows=1)))
    return plan


if __name__ == '__main__':
    import sys
    plan = prepare(float(sys.argv[1]) if len(sys.argv)>1 else time.time())
    print({k:plan[k] for k in ('task','query_sizes','synthetic_training_rows','deadline_unix')})
