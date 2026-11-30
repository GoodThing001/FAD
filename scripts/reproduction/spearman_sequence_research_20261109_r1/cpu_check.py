"""Verify token alignment, kernels and readout gradients before GPU calls."""
import importlib.metadata as metadata
import inspect
import json
import time

import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoConfig, AutoModel

from .models import RNAReadout, covariance, kernel_pair, loss_value, tokens_for
from .protocol import ASSETS, CFG, OUT, POSITIONS, load_data, read, write
from scripts.reproduction.spearman_pb_localrank_20261109_r1.adapters import verify_assets


def main():
    start = time.perf_counter()
    torch.set_num_threads(1)
    plan = read(CFG/'frozen_plan.json')
    frame,codes = load_data()
    ids, design, scaffold = tokens_for(frame.Sequence.tolist())
    assert len(design)==12 and len(scaffold)==137
    sample = F.one_hot(torch.as_tensor(codes[:16],dtype=torch.long),4).flatten(1).double()
    mismatch = codes[:16,None,:] != codes[None,:16,:]
    expected = (10**(-1/12))**mismatch.sum(2)
    for shared in (True,False):
        kernel = kernel_pair(shared,'cpu')
        result = covariance(kernel,sample,sample)
        assert np.allclose(result.detach().numpy(),expected,atol=1e-12)
        result.sum().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in kernel.parameters())
    config = AutoConfig.from_pretrained(ASSETS/'structRFM',local_files_only=True,attn_implementation='eager')
    config.num_hidden_layers = 2
    model = AutoModel.from_config(config)
    readout = RNAReadout(model.encoder.layer,design,scaffold)
    tokens = torch.as_tensor(ids[:2])
    with torch.no_grad():
        prefix = model.embeddings(input_ids=tokens)
    predictions = readout(prefix,torch.as_tensor(codes[:2],dtype=torch.long))
    loss_value(predictions,torch.tensor([0.,1.]),True).backward()
    assert predictions.shape==(2,) and torch.isfinite(predictions).all()
    assert all(p.grad is None for p in model.embeddings.parameters())
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in readout.parameters())
    frozen = verify_assets(plan)
    assert frozen['package_version']==plan['TabPFN']['package_version']
    record = dict(status='PASS',positions=list(POSITIONS),token_shape=list(ids.shape),
                  design_indices=design.tolist(),scaffold_count=len(scaffold),
                  kernel_source=inspect.getfile(type(kernel)),kernel_equivalence=True,
                  matched_readout_gradients=True,pfn=frozen,synthetic_CPU_forward_rows=2,
                  GPU_model_calls=0,wall_seconds=time.perf_counter()-start,
                  packages={p:metadata.version(p) for p in
                           ('torch','transformers','gpytorch','linear-operator','tabpfn','psutil')})
    write(OUT/'cpu_acceptance.json',record)
    print(json.dumps(record))


if __name__=='__main__':
    main()
