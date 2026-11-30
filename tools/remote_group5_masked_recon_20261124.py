"""Masked-reconstruction representation: does a masked-site autoencoder help?

Stage 1 (unsupervised, no labels): train an autoencoder on 12-site genotypes. A
random subset of sites is replaced by a MASK embedding and must be reconstructed
from the remaining sites. The corpus is the 5744 real genotypes plus 20,000
uniformly sampled genotypes, so the encoder sees the geometry of the whole design
space, not only the labelled rows.

Stage 2 (supervised): the 16 dimensional bottleneck is appended to the frozen
C12+M/J representation as extra numeric columns, and TabPFN is refitted on the
same 30 splits. Every quantity computed here is a deterministic function of the 12
design sites, so the only thing that can change is inductive bias, never the
information available.

  mr16   C12 + M/J + 16 autoencoder bottleneck dims
  mr16x  same, but the bottleneck is computed on the full 149 nt sequence
         (identical here: the scaffold is invariant, so this is a control)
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

from scripts.reproduction.spearman055_20261110 import pfn_subopt_stem2 as stem2
from scripts.reproduction.spearman055_20261110.pfn_group36 import _load_backend, estimator_parameters
from scripts.reproduction.spearman055_20261110.common import read, write

TAG = 'group5_masked_recon_20261124'
OUT = ROOT / 'reports/spearman055_20261110' / TAG
POOLED = ROOT / 'reports/spearman055_20261110/pooled3383_20261113'
G5 = ROOT / 'reports/spearman055_20261110/group5_20261123/features/group5_mj.npz'
G5_INPUT = ROOT / 'reports/spearman055_20261110/group5_20261123/input/group5_new_unique_2361.csv'
STATS_DEV = ROOT / 'reports/spearman055_20261110/group5_model_arms4_20261123/cells'
EXTRA_GENOTYPES = 20000
MASK_TOKEN = 4
BOTTLENECK = 16
EPOCHS = 12
AUTOENCODER_SEED = 20261124
TAKE = 20


class MaskedAutoencoder(nn.Module):
    def __init__(self, dim=8, hidden=64):
        super().__init__()
        self.embedding = nn.Embedding(5, dim)  # four bases plus the mask token
        self.encoder = nn.Sequential(nn.Linear(12 * dim, hidden), nn.ReLU(), nn.Linear(hidden, BOTTLENECK), nn.ReLU())
        self.decoder = nn.Sequential(nn.Linear(BOTTLENECK, hidden), nn.ReLU(), nn.Linear(hidden, 12 * 4))

    def forward(self, codes):
        hidden = self.encoder(self.embedding(codes).flatten(1))
        return hidden, self.decoder(hidden).view(-1, 12, 4)


def train_autoencoder(codes_corpus, device):
    torch.manual_seed(AUTOENCODER_SEED)
    generator = torch.Generator(device='cpu').manual_seed(AUTOENCODER_SEED)
    model = MaskedAutoencoder().to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=2e-3)
    data = torch.tensor(codes_corpus, dtype=torch.long)
    rows = torch.arange(12)
    history = []
    for epoch in range(EPOCHS):
        total, count = 0.0, 0
        order = torch.randperm(len(data), generator=generator)
        for start in range(0, len(data), 2048):
            batch = data[order[start:start + 2048]].to(device)
            n = len(batch)
            permutation = torch.rand(n, 12, generator=generator).to(device).argsort(dim=1)
            rank = torch.empty_like(permutation)
            rank.scatter_(1, permutation, rows.expand(n, 12).to(device))
            counts = torch.randint(1, 4, (n,), generator=generator).to(device)
            mask = rank < counts[:, None]
            masked = batch.clone()
            masked[mask] = MASK_TOKEN
            optimiser.zero_grad()
            _, logits = model(masked)
            losses = torch.nn.functional.cross_entropy(logits.reshape(-1, 4), batch.reshape(-1),
                                                       reduction='none').view(n, 12)
            loss = (losses * mask).sum() / mask.sum()
            loss.backward()
            optimiser.step()
            total += float(loss) * n
            count += n
        history.append(total / count)
    model.eval()
    return model, history


def spearman(y, p):
    return float(pearsonr(rankdata(y), rankdata(p)).statistic)


def batch_hits(y, score, ids, take=TAKE, lower_is_better=True):
    k = int(np.ceil(len(y) / 10))
    actual = set(np.lexsort((ids, y))[:k])
    order = np.lexsort((ids, score if lower_is_better else -score))
    return int(len(set(order[:take]) & actual))


def paired(base, other, generator):
    delta = np.asarray(other, float) - np.asarray(base, float)
    index = generator.integers(0, len(delta), (20000, len(delta)))
    low, high = np.quantile(delta[index].mean(axis=1), [.025, .975])
    return dict(mean_base=float(np.mean(base)), mean_other=float(np.mean(other)),
                delta_mean=float(delta.mean()), low=float(low), high=float(high),
                wins=int((delta > 1e-12).sum()), ties=int((np.abs(delta) <= 1e-12).sum()),
                losses=int((delta < -1e-12).sum()))


def main():
    started = time.perf_counter()
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 30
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
    codes = np.vstack([base_codes, g_codes])
    extra = np.vstack([base_extra, g_extra])
    y = np.concatenate([table.gbsa.to_numpy(float), g_table.gbsa.to_numpy(float)])
    pid = np.concatenate([table.candidate_id.to_numpy(str), g_table.candidate_id.to_numpy(str)])
    source = np.concatenate([table.source.to_numpy(str), np.asarray(['G5'] * len(g_table))])
    splits = read(POOLED / 'splits.json')[:limit]
    group = np.arange(3383, len(y), dtype=np.int64)

    # stage 1: unsupervised masked reconstruction over the design space
    generator_np = np.random.default_rng(AUTOENCODER_SEED)
    synthetic = generator_np.integers(0, 4, size=(EXTRA_GENOTYPES, 12)).astype(np.uint8)
    corpus = np.vstack([codes.astype(np.uint8), synthetic])
    model, history = train_autoencoder(corpus, device)
    with torch.no_grad():
        bottleneck, _ = model(torch.tensor(codes, dtype=torch.long, device=device))
    bottleneck = bottleneck.cpu().numpy().astype(np.float64)
    summary = dict(tag=TAG, date='2026-11-24', splits=limit,
                   encoder=dict(corpus=int(len(corpus)), real=int(len(codes)), synthetic=EXTRA_GENOTYPES,
                                bottleneck=BOTTLENECK, epochs=EPOCHS, seed=AUTOENCODER_SEED,
                                final_training_loss=float(history[-1])),
                   note='the bottleneck is a deterministic function of the 12 design sites; it can only change inductive bias',
                   identity=dict(device=str(device), torch=torch.__version__), records=[])

    assets = read(ROOT / 'configs/experiments/spearman055_20261110/assets.json')
    spec, identity = assets['TabPFN'], Path(assets['identity_root'])
    backend, identity_info = _load_backend(dict(
        source_path=str((identity / spec['source_path']).resolve(strict=True)),
        weight_path=str((identity / spec['weight_path']).resolve(strict=True))))
    torch_backend = backend.torch
    torch_backend.set_num_threads(1)
    torch_backend.backends.cuda.matmul.allow_tf32 = False
    torch_backend.backends.cudnn.allow_tf32 = False
    parameters = estimator_parameters(backend)
    summary['identity'] = identity_info

    for split in splits:
        seed = int(split['seed'])
        test = np.asarray(split['test'], dtype=np.int64)
        context = np.concatenate([np.sort(np.asarray(split['train'] + split['valid'], dtype=np.int64)), group])
        reference = np.load(STATS_DEV / str(seed) / 'statistics.npz')
        base_mean, base_median = reference['mean'], reference['median']
        d0 = source[test] == 'D0'
        record = dict(seed=seed,
                      baseline_global=spearman(y[test], base_mean),
                      baseline_d0=spearman(y[test][d0], base_mean[d0]),
                      baseline_hits20_median=batch_hits(y[test], base_median, pid[test]))
        cell = OUT / 'cells' / str(seed)
        cell.mkdir(parents=True, exist_ok=True)
        if (cell / 'predictions.npz').exists():
            saved = np.load(cell / 'predictions.npz')
            mean, median = saved['mean'], saved['median']
        else:
            x = stem2.mixed_frame(codes[context], extra[context])
            query = stem2.mixed_frame(codes[test], extra[test])
            for column in range(BOTTLENECK):
                x[f'mr{column}'] = bottleneck[context][:, column]
                query[f'mr{column}'] = bottleneck[test][:, column]
            model_pfn = backend.Regressor.create_default_for_version(backend.ModelVersion.V3_5, **parameters)
            model_pfn.fit(x, y[context])
            with torch.inference_mode():
                full = model_pfn.predict(query, output_type='full', quantiles=[0.5])
            mean = np.asarray(full['mean'], dtype=np.float64)
            median = np.asarray(full['median'], dtype=np.float64)
            del model_pfn
            torch.cuda.empty_cache()
            np.savez(cell / 'predictions.npz', mean=mean, median=median)
        record['mr_global'] = spearman(y[test], mean)
        record['mr_d0'] = spearman(y[test][d0], mean[d0])
        record['mr_hits20_median'] = batch_hits(y[test], median, pid[test])
        summary['records'].append(record)
        print(json.dumps({k: (round(v, 6) if isinstance(v, float) else v) for k, v in record.items()}), flush=True)
        write(OUT / 'summary.json', dict(summary, wall_seconds=time.perf_counter() - started))

    records = summary['records']
    generator = np.random.default_rng(2026112328)
    summary['contrasts'] = dict(
        global_spearman=paired([r['baseline_global'] for r in records], [r['mr_global'] for r in records], generator),
        d0_spearman=paired([r['baseline_d0'] for r in records], [r['mr_d0'] for r in records], generator),
        hits20=paired([r['baseline_hits20_median'] for r in records],
                      [r['mr_hits20_median'] for r in records], generator))
    summary['status'] = 'COMPLETE'
    write(OUT / 'summary.json', summary)
    for key, value in summary['contrasts'].items():
        print('%-14s base %.4f other %.4f delta %+.4f [%+.4f,%+.4f] W/T/L %d/%d/%d' % (
            key, value['mean_base'], value['mean_other'], value['delta_mean'], value['low'], value['high'],
            value['wins'], value['ties'], value['losses']))


if __name__ == '__main__':
    main()
