"""Saved search trajectories, paired summaries and one-shot packet production."""
import time
from .common import ARMS, key, decode, table, write, read, require
from .domain import choose_anchors
from .search import Geometry, search
from .selection import mechanism, nominate, assemble, save_packet

REASONS = ('initial', 'single', 'double', 'restart', 'idle_restart')


def save_search(folder, result):
    import numpy as np
    folder.mkdir(parents=True, exist_ok=False)
    trace = result['trace']
    np.savez_compressed(folder / 'queries.npz', key=np.asarray([r[0] for r in trace], dtype=np.uint32),
        prediction=np.asarray([r[1] for r in trace], dtype=np.float64),
        parent=np.asarray([-1 if r[2] is None else r[2] for r in trace], dtype=np.int32),
        reason=np.asarray([REASONS.index(r[3]) for r in trace], dtype=np.uint8),
        transition=np.asarray([r[4] for r in trace], dtype=np.uint16), chain=np.asarray([r[5] for r in trace], dtype=np.uint8))
    write(folder / 'events.json', result['events'])
    write(folder / 'summary.json', {k: result[k] for k in ('arm', 'seed', 'block', 'initial_points', 'cap', 'archive', 'stop_reason')})


def paired_summary(seed_records, seed=2026110801):
    import numpy as np
    contrasts = [('D1', 'R1'), ('D0', 'R0'), ('D1', 'D0'), ('R1', 'R0'), ('D1', 'G')]
    result = []
    for index, (a, b) in enumerate(contrasts):
        differences = np.asarray([r[b]-r[a] for r in seed_records], dtype=float)
        rng = np.random.default_rng(seed + index)
        boot = differences[rng.integers(0, len(differences), size=(10000, len(differences)))].mean(axis=1)
        flips = rng.choice([-1, 1], size=(10000, len(differences)))
        p = float((1 + np.count_nonzero(abs((flips*differences).mean(axis=1)) >= abs(differences.mean())-1e-15))/10001)
        result.append({'first': a, 'second': b, 'seeds': len(differences), 'mean_benefit': float(differences.mean()),
             'median_benefit': float(np.median(differences)), 'CI95': np.quantile(boot, [.025, .975]).tolist(),
             'wins': int((differences > 0).sum()), 'ties': int((differences == 0).sum()), 'losses': int((differences < 0).sum()),
             'sign_flip_p': p, 'primary': index == 0})
    running = 0.0
    for position, row in enumerate(sorted(result[1:], key=lambda r: r['sign_flip_p'])):
        running = max(running, min(1.0, (4-position)*row['sign_flip_p']))
        row['Holm_p'] = running
    return result


def run_seed(folder, domain, anchors, prediction, seed, cap=4096, transitions=4096):
    geometry = Geometry(domain['X'])
    results, comparisons, curves = [], [], []
    for block in range(8):
        group = []
        for arm in ARMS:
            result = search(arm, seed, block, anchors, geometry, domain['P'], prediction, cap, transitions)
            save_search(folder / f'block_{block}' / arm, result)
            group.append(result)
            results.append(result)
        prefix = min(len(r['trace']) for r in group)
        require(prefix > 0, 'EMPTY_COMMON_PREFIX')
        for result in group:
            comparisons.append({'seed': seed, 'block': block, 'arm': result['arm'], 'common_queries': prefix,
                  'actual_queries': len(result['trace']), 'min_pred_common': min(r[1] for r in result['trace'][:prefix]),
                  'min_pred_full': min(result['seen'].values()),
                  'pool_boundaries': sum(r['stall_type'] == 'POOL_BOUNDARY' for r in result['events'])})
            for checkpoint in (256, 1024, 4096):
                common_at_checkpoint = min(checkpoint, prefix)
                curves.append({'seed': seed, 'block': block, 'arm': result['arm'], 'nominal_queries': checkpoint,
                    'common_queries': common_at_checkpoint,
                    'min_pred_common': min(r[1] for r in result['trace'][:common_at_checkpoint])})
    table(folder / 'common_prefix.csv', comparisons, list(comparisons[0]))
    table(folder / 'query_checkpoints.csv', curves, list(curves[0]))
    return results, {arm: sum(r['min_pred_common'] for r in comparisons if r['arm'] == arm)/8 for arm in ARMS}


def finish_packet(task, domain, reference, prediction, cap=4096, transitions=4096, fixture=False):
    anchors = choose_anchors(domain, prediction)
    results, summary = run_seed(task / 'prospective', domain, anchors, prediction, 2026110501, cap, transitions)
    relations = mechanism(domain, anchors, prediction)
    nominations = nominate(results, domain['known'], {r['key'] for r in domain['reserved']})
    output = assemble(domain, relations, nominations, reference, prediction, fixture)
    save_packet(task / 'main', output, relations, nominations, anchors, domain, prediction, fixture)
    write(task / 'prospective_summary.json', {'seed': 2026110501, 'mean_min_prediction_by_arm': summary,
          'CPU_fixture_only': fixture, 'actual_real_labels': 0})
    return output


def run_matrix(task, domain, reference, prediction, started):
    for phase, seeds in [('development', range(2026110201, 2026110231)), ('confirmation', range(2026110301, 2026110401))]:
        records = []
        for seed in seeds:
            require(time.time()-started <= 86400, 'TASK_CALENDAR_LIMIT')
            _, record = run_seed(task / phase / str(seed), domain, choose_anchors(domain, prediction), prediction, seed)
            records.append(record)
            write(task / 'progress.json', {'phase': phase, 'seed': seed, 'seeds_completed_in_phase': len(records), 'model_calls_added_by_search': 0})
        write(task / (phase+'_paired.json'), paired_summary(records))
        table(task / (phase+'_seed_metrics.csv'), [{'seed': seed, **r} for seed, r in zip(seeds, records)], ['seed']+list(ARMS))
    return finish_packet(task, domain, reference, prediction)
