"""Site-embedding neural network, the one model family not yet tested here.

Embedding(4 -> 8) for each of the 12 design sites, concatenated with the two
NUPACK M/J values, through a small MLP with dropout. Trained by Adam on an inner
85/15 split of the context (early stopping on the inner validation), then used to
score the 508 test rows. 30 splits, compared with the frozen TabPFN cell.
"""
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path('/home/hzeng/project/FAD_clean/workspaces/FAD_SPEARMAN055_20261110')
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import rankdata, pearsonr

from scripts.reproduction.spearman055_20261110.common import read, write

TAG = 'group5_nn_20261123'
OUT = ROOT / 'reports/spearman055_20261110' / TAG
POOLED = ROOT / 'reports/spearman055_20261110/pooled3383_20261113'
G5 = ROOT / 'reports/spearman055_20261110/group5_20261123/features/group5_mj.npz'
G5_INPUT = ROOT / 'reports/spearman055_20261110/group5_20261123/input/group5_new_unique_2361.csv'
FROZEN = ROOT / 'reports/spearman055_20261110/group5_added_20261123'
VARIANTS = {'nn_e8': dict(dim=8, hidden=(128, 64), dropout=0.1),
            'nn_e16': dict(dim=16, hidden=(256, 128), dropout=0.2)}
EPOCHS = 400
INNER_FRACTION = 0.15


def spearman(y, p):
    return float(pearsonr(rankdata(y), rankdata(p)).statistic)


def metrics(y, p, ids):
    k = int(np.ceil(len(y) / 10))
    actual = np.lexsort((ids, y))
    predicted = np.lexsort((ids, p))
    return dict(spearman=spearman(y, p),
                top10_recall=float(len(set(actual[:k]) & set(predicted[:k])) / k),
                hits20=int(len(set(actual[:k]) & set(predicted[:20]))),
                best10_regret=float(y[predicted[:10]].min() - y.min()))


class Net(nn.Module):
    def __init__(self, dim, hidden, dropout):
        super().__init__()
        self.embeddings = nn.ModuleList([nn.Embedding(4, dim) for _ in range(12)])
        width = 12 * dim + 2
        layers = []
        for size in hidden:
            layers += [nn.Linear(width, size), nn.ReLU(), nn.Dropout(dropout)]
            width = size
        layers += [nn.Linear(width, 1)]
        self.head = nn.Sequential(*layers)

    def forward(self, codes, extra):
        parts = [embedding(codes[:, index]) for index, embedding in enumerate(self.embeddings)]
        parts.append(extra)
        return self.head(torch.cat(parts, dim=1)).squeeze(-1)


def fit_predict(codes, extra, train_rows, train_y, test_rows, settings, seed, device):
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    net = Net(settings['dim'], settings['hidden'], settings['dropout']).to(device)
    optimiser = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.MSELoss()
    order = torch.randperm(len(train_rows), generator=generator)
    inner = int(len(train_rows) * INNER_FRACTION)
    valid_index, train_index = order[:inner], order[inner:]
    train_codes = torch.tensor(codes[train_rows], dtype=torch.long, device=device)
    train_extra = torch.tensor(extra[train_rows], dtype=torch.float32, device=device)
    train_target = torch.tensor(train_y[train_rows], dtype=torch.float32, device=device)
    valid_codes = train_codes[valid_index]
    valid_extra = train_extra[valid_index]
    valid_target = train_target[valid_index]
    fit_codes, fit_extra, fit_target = train_codes[train_index], train_extra[train_index], train_target[train_index]
    best, best_state, patience = float('inf'), None, 0
    for epoch in range(EPOCHS):
        net.train()
        optimiser.zero_grad()
        loss = loss_fn(net(fit_codes, fit_extra), fit_target)
        loss.backward()
        optimiser.step()
        if epoch % 5 == 4:
            net.eval()
            with torch.no_grad():
                valid_loss = float(loss_fn(net(valid_codes, valid_extra), valid_target))
            if valid_loss < best - 1e-6:
                best, best_state, patience = valid_loss, {k: v.detach().clone() for k, v in net.state_dict().items()}, 0
            else:
                patience += 1
                if patience >= 8:
                    break
    if best_state is not None:
        net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        prediction = net(torch.tensor(codes[test_rows], dtype=torch.long, device=device),
                         torch.tensor(extra[test_rows], dtype=torch.float32, device=device))
    return prediction.cpu().numpy().astype(np.float64), best


def main():
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    variants = sys.argv[2].split(',') if len(sys.argv) > 2 else list(VARIANTS)
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    table = pd.read_csv(POOLED / 'dataset.csv', encoding='utf-8-sig')
    g_table = pd.read_csv(G5_INPUT, encoding='utf-8-sig').sort_values('candidate_id').reset_index(drop=True)
    with np.load(POOLED / 'features.npz', allow_pickle=False) as base:
        base_codes, base_extra = base['codes'], base['extra'].astype(np.float64)
        assert np.array_equal(base['candidate_id'].astype(str), table.candidate_id.to_numpy(str))
    with np.load(G5, allow_pickle=False) as group_features:
        g_codes, g_extra = group_features['codes'], group_features['extra'].astype(np.float64)
        assert np.array_equal(group_features['candidate_id'].astype(str), g_table.candidate_id.to_numpy(str))
    codes = np.vstack([base_codes, g_codes]).astype(np.int64)
    extra = np.vstack([base_extra, g_extra])
    extra = (extra - extra.mean(axis=0)) / extra.std(axis=0)
    y = np.concatenate([table.gbsa.to_numpy(float), g_table.gbsa.to_numpy(float)])
    pid = np.concatenate([table.candidate_id.to_numpy(str), g_table.candidate_id.to_numpy(str)])
    splits = read(POOLED / 'splits.json')[:limit]
    group = np.arange(3383, len(y), dtype=np.int64)

    summary = dict(tag=TAG, date='2026-11-23', variants={k: VARIANTS[k] for k in variants},
                   epochs=EPOCHS, inner_fraction=INNER_FRACTION, device=str(device), records=[])
    started = time.perf_counter()
    for split in splits:
        seed = int(split['seed'])
        test = np.asarray(split['test'], dtype=np.int64)
        rows = np.concatenate([np.sort(np.asarray(split['train'] + split['valid'], dtype=np.int64)), group])
        reference = np.load(FROZEN / 'cells' / f'{seed}_plus' / 'prediction.npy')
        record = dict(seed=seed, frozen_spearman=spearman(y[test], reference),
                      frozen_hits20=metrics(y[test], reference, pid[test])['hits20'])
        for variant in variants:
            prediction, inner_loss = fit_predict(codes, extra, rows, y, test, VARIANTS[variant], seed, device)
            values = metrics(y[test], prediction, pid[test])
            record[variant + '_spearman'] = values['spearman']
            record[variant + '_hits20'] = values['hits20']
            record[variant + '_inner_loss'] = float(inner_loss)
        summary['records'].append(record)
        print(json.dumps({k: (round(v, 6) if isinstance(v, float) else v) for k, v in record.items()}), flush=True)
        write(OUT / 'summary.json', dict(summary, wall_seconds=time.perf_counter() - started))
    records = summary['records']
    generator = np.random.default_rng(2026112322)
    summary['contrasts'] = {}
    for variant in variants:
        delta = np.asarray([r[variant + '_spearman'] for r in records]) - np.asarray([r['frozen_spearman'] for r in records])
        index = generator.integers(0, len(delta), (20000, len(delta)))
        low, high = np.quantile(delta[index].mean(axis=1), [.025, .975])
        summary['contrasts'][variant] = dict(
            spearman_mean=float(np.mean([r[variant + '_spearman'] for r in records])),
            delta_mean=float(delta.mean()), low=float(low), high=float(high),
            wins=int((delta > 1e-12).sum()), losses=int((delta < -1e-12).sum()),
            hits20_mean=float(np.mean([r[variant + '_hits20'] for r in records])))
    summary['frozen_mean'] = float(np.mean([r['frozen_spearman'] for r in records]))
    summary['status'] = 'COMPLETE'
    summary['wall_seconds'] = time.perf_counter() - started
    write(OUT / 'summary.json', summary)
    for variant in variants:
        item = summary['contrasts'][variant]
        print('%-8s Sp %.6f dSp %+.6f [%+.6f,%+.6f] W/L %d/%d hits20 %.3f' % (
            variant, item['spearman_mean'], item['delta_mean'], item['low'], item['high'],
            item['wins'], item['losses'], item['hits20_mean']))


if __name__ == '__main__':
    main()
