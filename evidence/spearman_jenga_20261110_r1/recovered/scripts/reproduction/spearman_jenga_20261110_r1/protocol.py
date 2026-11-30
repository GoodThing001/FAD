"""Freeze the inputs, paired partitions, costs and decision rules once."""
import re
import time

from scripts.reproduction.spearman_pb_localrank_20261109_r1.protocol import FINAL_SEED, make_split
from scripts.reproduction.spearman_relations_20261109_r1.protocol import (
    ROOT, INPUTS, POSITIONS, _input_records, load_data, read, write,
)

TAG = 'spearman_jenga_20261110_r1'
CFG = ROOT/'configs/experiments'/TAG
OUT = ROOT/'reports'/TAG
TASKS = ('OLD', 'NEW', 'A_GROUP')
ARMS = ('P_B', 'K_SITE', 'K_JENGA')
CANDIDATES = ('K_JENGA',)
STARTS = (71110001, 71210001, 71310001)
EPIK_REVISION = '08b5755779b27f307a0ed5ee5c2a1e9c4beb71ad'
CAPS = dict(pfn_context=94, pfn_predict=98, pfn_view=784,
            kernel_fit=188, kernel_step=37240, outer_predict=294)


def prepare():
    assert not (CFG/'frozen_plan.json').exists(), 'Task is already frozen'
    started = time.time()
    prior = read(ROOT/'configs/experiments/spearman_sequence_research_20261109_r1/frozen_plan.json')
    _, reference, identities = _input_records()
    frame, _ = load_data()
    reserved = {seed for start in STARTS for seed in range(start, start+30)}
    searched, matches = 0, []
    for path in (ROOT/'configs/experiments').rglob('*'):
        if not path.is_file() or path.suffix not in ('.json', '.csv', '.txt', '.md') or CFG in path.parents:
            continue
        used = {int(x) for x in re.findall(r'(?<!\d)71[123]10\d{3}(?!\d)', path.read_text(encoding='utf-8-sig'))}
        if used & reserved:
            matches.append(dict(path=path.relative_to(ROOT).as_posix(), seeds=sorted(used & reserved)))
        searched += 1
    assert not matches, matches
    sources, groups = frame.source.to_numpy(), frame.A.to_numpy()
    development = [make_split(task, seed, sources, groups)
                   for task, start in zip(TASKS, STARTS) for seed in range(start, start+30)]
    repeat = [dict(s, phase='repeat') for s in development if s['seed'] in STARTS]
    plan = dict(task=TAG, dataset_id='fad_latest_20261021', inputs=INPUTS,
        input_sha256=identities, sources=dict(D0=2004, N=900, R_identity_only=100),
        reference=reference, positions=list(POSITIONS), model_seed=FINAL_SEED,
        TabPFN=prior['TabPFN'], identity_root=prior['identity_root'], epik_revision=EPIK_REVISION,
        arms=list(ARMS), candidates=list(CANDIDATES), seed_starts=list(STARTS),
        caps=CAPS, contexts_total=282, predictions_total=294,
        allocation=dict(synthetic=dict(contexts=3, predictions=15),
                        development=dict(contexts=270, predictions=270),
                        cold_repeat=dict(contexts=9, predictions=9)),
        kernel=dict(alphabet='ACGU', positions=list(POSITIONS), dtype='float64',
                    initial_q=10**(-1/12), initial_variance=1., initial_noise=.1,
                    initial_Jenga_allele_probabilities=[.25]*4, jitter=1e-6,
                    optimizer='Adam', learning_rate=.05, steps=200,
                    delivery='last_step', target_transform='training_mean_and_population_std'),
        kernel_steps=200, synthetic_kernel_steps=20,
        query_sizes=[401, 535, max(668, max(len(s['test']) for s in development))],
        synthetic_training_rows=max(len(s['train']) for s in development),
        synthetic_seed=2026111011, model_stage_seconds=21600, active_wall_seconds=28800,
        started_unix=started, deadline_unix=started+28800, reserve_seconds=1800,
        safety_multiplier=1.25, gpu_processes=1, cpu_auxiliary_max=2,
        gpu_process_GiB=28, process_tree_rss_GiB=24, blas_threads=1,
        bootstrap_draws=20000, cluster_draws=2000, bootstrap_seed=2026111012,
        min_old_delta=.01, old_win_fraction=.6, protection_sp=-.01,
        protection_recall=-.01, protection_regret=.5,
        primary_comparison='K_JENGA minus P_B', mechanism_comparison='K_JENGA minus K_SITE',
        primary_interval=.95, confirmation_authorized=False, automatic_retries=0,
        R_labels_read=False, S_labels_read=False, new_measurements=False,
        promotion='Only a proposal for separately authorized confirmation after all gates pass')
    write(CFG/'splits.json', dict(development=development, repeat=repeat))
    write(CFG/'frozen_plan.json', plan)
    write(CFG/'seed_occupancy.json', dict(status='PASS', files=searched, starts=STARTS, matches=matches))
    write(CFG/'execute.json', dict(name=TAG, dataset_id=plan['dataset_id'],
          entrypoint=f'scripts/reproduction/{TAG}/driver.py', arguments={'data':INPUTS['D0']},
          acceptance=dict(expect_marker='DONE', expect_exit_code=0, expected_rows=1)))
    write(ROOT/'evidence'/TAG/'input_admission.json', dict(status='PASS', input_sha256=identities,
          sources=plan['sources'], R_truth_read=False, S_truth_read=False))
    return plan


if __name__ == '__main__':
    p = prepare()
    print({k:p[k] for k in ('task','query_sizes','synthetic_training_rows','deadline_unix','caps')})
