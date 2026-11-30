"""Official frozen RNA-FM loading and label-free sequence encoding."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
import time

import numpy as np

from .common import ROOT, POSITIONS, views


def load_official(plan):
    import torch
    spec=plan["encoder"]
    location=ROOT/spec["weight_path"]
    if not location.is_file():
        raise FileNotFoundError(location)
    digest=hashlib.sha256()
    with location.open("rb") as stream:
        for chunk in iter(lambda:stream.read(4*1024*1024),b""):
            digest.update(chunk)
    if digest.hexdigest()!=spec["public_weight_sha256"]:
        raise ValueError("locked_weight_identity_mismatch")
    sys.path.insert(0,str(ROOT/spec["source_path"]))
    import fm
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    started=time.perf_counter()
    with torch.serialization.safe_globals([argparse.Namespace]):
        model,alphabet=fm.pretrained.rna_fm_t12(str(location))
    seconds=time.perf_counter()-started
    return model,alphabet,fm,seconds


class Encoder:
    def __init__(self, model, alphabet):
        import torch
        self.torch=torch
        self.model=model.requires_grad_(False).eval().to("cuda:0")
        self.alphabet=alphabet
        self.convert=alphabet.get_batch_converter()
        self.forward_batches=0
        self.gpu_seconds=0.0

    def encode(self,sequences):
        torch=self.torch
        ordered,pooled=[],[]
        for offset in range(0,len(sequences),4):
            batch=list(sequences[offset:offset+4])
            if any(len(s)!=149 or set(s)-set("ACGU") for s in batch):
                raise ValueError("unsupported_sequence")
            _,_,tokens=self.convert([(str(i),s) for i,s in enumerate(batch)])
            if tokens.shape[1]!=151:
                raise ValueError("token_length")
            for i,s in enumerate(batch):
                if any(self.alphabet.get_tok(tokens[i,p].item())!=s[p-1] for p in POSITIONS):
                    raise ValueError("token_position_mapping")
            tokens=tokens.to("cuda:0")
            start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            with torch.inference_mode():
                start.record()
                hidden=self.model(tokens,repr_layers=[12],return_contacts=False)["representations"][12]
                end.record()
                end.synchronize()
                self.gpu_seconds+=start.elapsed_time(end)/1000
                a=hidden[:,POSITIONS.tolist(),:].reshape(len(batch),7680).cpu().numpy()
                b=torch.cat((hidden[:,115:120].mean(1),hidden[:,133:140].mean(1)),dim=1).cpu().numpy()
            if not np.isfinite(a).all() or not np.isfinite(b).all():
                raise ValueError("nonfinite_encoder_output")
            ordered.append(a)
            pooled.append(b)
            self.forward_batches+=1
        return np.concatenate(ordered),np.concatenate(pooled)

    def close(self):
        del self.model
        gc.collect()
        self.torch.cuda.empty_cache()


def end_to_end(engine,sequences,parts,transforms,head):
    from .common import p12,transform,predict
    started=time.perf_counter()
    before=engine.forward_batches
    ordered,pooled=engine.encode(sequences)
    raw={"P12":p12(sequences),"pretrained_ORDERED":ordered,"pretrained_FRAGMENT_POOL":pooled}
    x=np.concatenate([transform(raw[part],transforms[part]) for part in parts],axis=1)
    prediction=predict(x,head)
    return prediction,{"seconds":time.perf_counter()-started,"forward_batches":engine.forward_batches-before,
                       "sequences":len(sequences),"cache_used":False}
