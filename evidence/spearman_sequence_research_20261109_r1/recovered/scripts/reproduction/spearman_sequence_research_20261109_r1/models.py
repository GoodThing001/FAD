"""Exact sequence GP and position-preserving RNA readout."""
import copy
import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .protocol import ASSETS, FINAL_SEED, POSITIONS, seed_for
from scripts.reproduction.spearman_gain_20261109_r1.protocol import spearman


def kernel_pair(shared, device):
    from epik.kernel import ConnectednessKernel, ExponentialKernel
    cls = ExponentialKernel if shared else ConnectednessKernel
    q = 10**(-1/12)
    theta = torch.full((1 if shared else 12,), math.log((1-q)/(1+3*q)), dtype=torch.float64)
    return cls(4, 12, theta0=theta, log_var0=torch.zeros(1, dtype=theta.dtype),
               use_keops=False).to(device=device, dtype=theta.dtype)


def covariance(kernel, left, right):
    # EpiK allocates site matrices in the default dtype. Use its FP64 factors
    # and an out-of-place product so both signs of the site correlations can backpropagate.
    dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        site = kernel.get_site_kernels()
    finally:
        torch.set_default_dtype(dtype)
    gram = kernel.log_var.exp()
    for i, factor in enumerate(site):
        part = slice(4*i,4*i+4)
        gram = gram * (left[:,part] @ factor @ right[:,part].T)
    return gram


class SequenceGP:
    def __init__(self, codes, y, shared, steps, ledger):
        self.kernel = kernel_pair(shared, 'cuda')
        self.train = self.encode(codes)
        self.mean, self.scale = float(y.mean()), float(y.std())
        assert self.scale > 0
        targets = torch.as_tensor((y-self.mean)/self.scale, device='cuda').reshape(-1, 1)
        noise = nn.Parameter(torch.tensor(math.log(.1), dtype=torch.float64, device='cuda'))
        optimizer = torch.optim.Adam([*self.kernel.parameters(), noise], lr=.05)
        eye = torch.eye(len(y), dtype=torch.float64, device='cuda')
        self.loss = []
        ledger.add(kernel_fit=1)
        for _ in range(steps):
            ledger.add(kernel_step=1)
            optimizer.zero_grad(set_to_none=True)
            cov = covariance(self.kernel,self.train,self.train) + (noise.exp()+1e-6)*eye
            lower = torch.linalg.cholesky(cov)
            alpha = torch.cholesky_solve(targets, lower)
            nll = (.5*(targets*alpha).sum()+lower.diagonal().log().sum())/len(y)
            assert bool(torch.isfinite(nll)), 'Nonfinite GP objective'
            nll.backward()
            optimizer.step()
            self.loss.append(float(nll.detach()))
        with torch.no_grad():
            self.noise = float(noise.exp())
            cov = covariance(self.kernel,self.train,self.train) + (self.noise+1e-6)*eye
            self.alpha = torch.cholesky_solve(targets, torch.linalg.cholesky(cov))

    @staticmethod
    def encode(codes):
        return F.one_hot(torch.as_tensor(codes, dtype=torch.long, device='cuda'), 4).flatten(1).double()

    @torch.no_grad()
    def predict(self, codes):
        cross = covariance(self.kernel,self.encode(codes),self.train)
        return (cross @ self.alpha).flatten().cpu().numpy()*self.scale+self.mean

    def record(self):
        rho = self.kernel.theta.detach().exp().cpu().numpy().flatten()
        return dict(rho=rho.tolist(), q=((1-rho)/(1+3*rho)).tolist(),
                    variance=float(self.kernel.log_var.detach().exp()), noise=self.noise,
                    target_mean=self.mean, target_scale=self.scale, step_nll=self.loss)


def tokens_for(sequences):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(ASSETS/'structRFM', local_files_only=True)
    batch = tokenizer(list(sequences), return_offsets_mapping=True)
    offsets = np.asarray(batch['offset_mapping'])
    ids = np.asarray(batch['input_ids'])
    indices = np.flatnonzero(offsets[0, :, 1] > offsets[0, :, 0])
    expected = np.column_stack((np.arange(149), np.arange(1,150)))
    assert np.all(offsets[:,indices] == expected) and len(indices)==149
    bases = tokenizer.get_vocab()
    expected_ids = np.asarray([[bases[base] for base in seq] for seq in sequences])
    assert np.array_equal(ids[:,indices], expected_ids), 'RNA token alignment'
    design = indices[np.asarray(POSITIONS)-1]
    scaffold = np.setdiff1d(indices, design)
    return ids, design, scaffold


def last_states(layers, state, design, scaffold):
    weights = []
    hook = layers[-1].attention.self.register_forward_hook(
        lambda module, inputs, result: weights.append(result[1]))
    try:
        for layer in layers:
            result = layer(state, output_attentions=True)
            state = result[0] if isinstance(result, tuple) else result
    finally:
        hook.remove()
    assert len(weights)==1 and weights[0].ndim==4 and weights[0].shape[1]==12
    attention = weights[0][:,:,design,:][:,:,:,scaffold].mean(dim=1)
    context = (attention @ state[:,scaffold]) / attention.sum(dim=-1, keepdim=True)
    return torch.stack((state[:,design], context), dim=2)


class RNAReadout(nn.Module):
    def __init__(self, layers, design, scaffold):
        super().__init__()
        self.layers = layers
        self.design, self.scaffold = design, scaffold
        self.token_projection = nn.Linear(768, 32)
        self.scaffold_projection = nn.Linear(768, 32)
        self.head = nn.Sequential(nn.Linear(816,64), nn.GELU(), nn.Dropout(.1), nn.Linear(64,1))

    def forward(self, hidden, codes):
        if self.layers is not None:
            hidden = last_states(self.layers, hidden, self.design, self.scaffold)
        h = self.token_projection(hidden[:,:,0])
        g = self.scaffold_projection(hidden[:,:,1])
        bases = F.one_hot(codes, 4).flatten(1).float()
        return self.head(torch.cat((torch.cat((h,g),-1).flatten(1),bases),1)).flatten()


class RNACache:
    """Share only deterministic, label-free frozen prefixes across folds."""
    def __init__(self, sequences, random, folder, ledger, frozen_only=False):
        from transformers import AutoConfig, AutoModel
        torch.manual_seed(FINAL_SEED)
        start = time.perf_counter()
        path = ASSETS/'structRFM'
        ids, self.design, self.scaffold = tokens_for(sequences)
        config = AutoConfig.from_pretrained(path, local_files_only=True, attn_implementation='eager')
        assert config.hidden_size==768 and config.num_hidden_layers==12 and config.num_attention_heads==12
        if random:
            model = AutoModel.from_config(config)
        else:
            model, info = AutoModel.from_pretrained(path, config=config, local_files_only=True,
                                                   output_loading_info=True)
            assert not info.get('mismatched_keys')
            assert all('pooler' in key for key in info['missing_keys']), info['missing_keys']
        assert all(p.dtype==torch.float32 for p in model.parameters())
        self.tail = copy.deepcopy(model.encoder.layer[-2:]).cpu()
        self.prefix_file = folder / ('random_prefix.npy' if random else 'pretrained_prefix.npy')
        self.frozen_file = folder / 'pretrained_readout.npy'
        self.cache_cost = dict(random=random, rows=len(ids), model_load_seconds=time.perf_counter()-start,
                               token_length=ids.shape[1], design_token_indices=self.design.tolist(),
                               scaffold_token_count=len(self.scaffold))
        if not self.prefix_file.exists():
            start = time.perf_counter()
            model = model.eval().to('cuda')
            partial = self.prefix_file.with_suffix('.part')
            arr = np.lib.format.open_memmap(partial, mode='w+', dtype=np.float32,
                                           shape=(*ids.shape,768))
            with torch.no_grad():
                for first in range(0,len(ids),32):
                    subset = torch.as_tensor(ids[first:first+32],device='cuda')
                    ledger.add(rna_prefix_batch=1, rna_prefix_rows=len(subset))
                    hidden = model.embeddings(input_ids=subset)
                    for layer in model.encoder.layer[:10]:
                        result = layer(hidden)
                        hidden = result[0] if isinstance(result,tuple) else result
                    arr[first:first+len(subset)] = hidden.cpu().numpy()
            arr.flush()
            del arr
            partial.replace(self.prefix_file)
            self.cache_cost['prefix_generation_seconds'] = time.perf_counter()-start
        del model
        self.prefix = torch.as_tensor(np.load(self.prefix_file),device='cuda')
        self.frozen = None
        if frozen_only:
            self.prepare_frozen(ledger)

    def prepare_frozen(self, ledger):
        if self.frozen is None:
            if not self.frozen_file.exists():
                start = time.perf_counter()
                layers = copy.deepcopy(self.tail).eval().to('cuda')
                results = []
                with torch.no_grad():
                    for hidden in self.prefix.split(32):
                        ledger.add(rna_frozen_batch=1, rna_frozen_rows=len(hidden))
                        results.append(last_states(layers,hidden,self.design,self.scaffold).cpu().numpy())
                np.save(self.frozen_file, np.concatenate(results))
                self.cache_cost['frozen_readout_seconds'] = time.perf_counter()-start
            self.frozen = torch.as_tensor(np.load(self.frozen_file),device='cuda')

    def model(self, frozen):
        torch.manual_seed(FINAL_SEED)
        tail = None if frozen else copy.deepcopy(self.tail)
        return RNAReadout(tail, self.design, self.scaffold).to('cuda')


def loss_value(prediction, truth, rank_loss):
    huber = F.huber_loss(prediction, truth, delta=1.)
    if not rank_loss:
        return huber
    i,j = torch.triu_indices(len(truth),len(truth),offset=1,device=truth.device)
    sign = torch.sign(truth[i]-truth[j])
    keep = sign != 0
    ranking = (F.softplus(-sign*(prediction[i]-prediction[j]))*keep).sum()/keep.sum().clamp_min(1)
    return .75*huber+.25*ranking


@torch.no_grad()
def rna_predict(model, hidden, codes, indices, ledger, kind):
    model.eval()
    values = []
    for rows in np.array_split(indices, math.ceil(len(indices)/32)):
        ledger.add(**{f'rna_{kind}_batch':1, f'rna_{kind}_rows':len(rows)})
        values.append(model(hidden[rows],codes[rows]).cpu().numpy())
    return np.concatenate(values).astype(np.float64)


def fit_rna(cache, codes, truth, spec, arm, max_epochs, ledger, folder):
    frozen = arm=='S_FROZEN'
    if frozen:
        cache.prepare_frozen(ledger)
    hidden = cache.frozen if frozen else cache.prefix
    codes = torch.as_tensor(codes,device='cuda',dtype=torch.long)
    records = []
    chosen = max_epochs
    for stage, train in [('F',spec['F']),('refit',spec['train'])]:
        ledger.add(rna_stage=1)
        train = np.asarray(train)
        mean, scale = float(truth[train].mean()), float(truth[train].std())
        assert scale > 0
        target = torch.as_tensor((truth[train]-mean)/scale,device='cuda',dtype=torch.float32)
        model = cache.model(frozen)
        groups = [{'params':[p for name,p in model.named_parameters() if not name.startswith('layers.')],
                   'lr':1e-3}]
        if not frozen:
            groups.append({'params':model.layers.parameters(),'lr':1e-5})
        optimizer = torch.optim.AdamW(groups,weight_decay=.01)
        rng = np.random.default_rng(seed_for(spec['seed'],2))
        best = -np.inf
        history = []
        validation = []
        stage_start = time.perf_counter()
        for epoch in range(1,(max_epochs if stage=='F' else chosen)+1):
            ledger.add(rna_epoch=1)
            model.train()
            order = rng.permutation(len(train))
            total_loss = torch.zeros((),device='cuda')
            for start in range(0,len(order),32):
                batch = order[start:start+32]
                rows = train[batch]
                ledger.add(rna_train_batch=1,rna_train_rows=len(rows))
                optimizer.zero_grad(set_to_none=True)
                pred = model(hidden[rows],codes[rows])
                loss = loss_value(pred,target[batch],arm=='S_RANK')
                loss.backward()
                optimizer.step()
                total_loss += loss.detach()*len(rows)
            avg = float(total_loss)/len(train)
            assert math.isfinite(avg), 'Nonfinite RNA training loss'
            record = dict(epoch=epoch, loss=avg)
            if stage=='F':
                v = np.asarray(spec['V'])
                ledger.add(rna_validation=1)
                score = rna_predict(model,hidden,codes,v,ledger,'validation')
                validation.append(score)
                sp = spearman(truth[v],score)
                record['validation_sp'] = sp
                if sp is not None and sp>best:
                    best, chosen = sp, epoch
                assert best > -np.inf, 'Undefined validation Spearman'
            history.append(record)
            ledger.save()
            if stage=='F' and epoch-chosen>=5:
                break
        records.append(dict(stage=stage, target_mean=mean,target_scale=scale,
                            rows=len(train), history=history, chosen_epochs=chosen,
                            seconds=time.perf_counter()-stage_start))
        if validation:
            np.savez_compressed(folder/'validation.npz', rows=v, truth=truth[v], scores=validation)
    return model,hidden,codes,mean,scale,records
