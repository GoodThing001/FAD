"""CPU-only acceptance of partitions, category semantics and kernel arithmetic."""
import inspect
import importlib.metadata as metadata
import sys
import time
import numpy as np
import torch
from torch.nn import functional as F
from .models import kernel_for, covariance, site_factors
from .protocol import CFG, OUT, TASKS, read, write, load_data
from scripts.reproduction.spearman_pb_localrank_20261109_r1.protocol import validate_split, encode_features


def main():
    start, cpu = time.perf_counter(),time.process_time()
    torch.set_num_threads(1)
    plan, splits = read(CFG/'frozen_plan.json'),read(CFG/'splits.json')
    frame,codes = load_data()
    for spec in splits['development']+splits['repeat']:
        validate_split(spec,frame.source.to_numpy(),frame.A.to_numpy())
    assert len(splits['development'])==90 and len(splits['repeat'])==3
    assert plan['query_sizes'][:2]==[401,535] and max(plan['query_sizes'])>=668
    x = torch.as_tensor(codes[:24].astype(np.int64))
    x = F.one_hot(x,4).flatten(1).double()
    kernels = {arm:kernel_for(arm,'cpu') for arm in ('K_SITE','K_JENGA')}
    initial = {arm:covariance(kernel,x,x).detach().numpy() for arm,kernel in kernels.items()}
    init_error = float(abs(initial['K_SITE']-initial['K_JENGA']).max())
    assert init_error<1e-12, ('Matched covariance',init_error)
    rng = np.random.default_rng(2026111014)
    k = kernels['K_JENGA']
    with torch.no_grad():
        k.theta[:,1:].copy_(torch.as_tensor(rng.normal(0,.3,(12,4))))
    theta = k.theta.detach().numpy()
    pi = np.exp(theta[:,1:])/np.exp(theta[:,1:]).sum(1,keepdims=True)
    rho = np.exp(theta[:,0])
    factors = (1-rho[:,None,None])/np.sqrt(
        (1+(1-pi)/pi*rho[:,None])[:,:,None]*(1+(1-pi)/pi*rho[:,None])[:,None,:])
    for factor in factors:
        np.fill_diagonal(factor,1.)
    official = site_factors(k).detach().numpy()
    formula_error = float(abs(official-factors).max())
    assert formula_error<1e-12
    gram = covariance(k,x,x)
    gram.sum().backward()
    analytic = float(k.theta.grad[5,2])
    origin = float(k.theta[5,2].detach())
    samples = []
    for increment in (-1e-6,1e-6):
        with torch.no_grad():
            k.theta[5,2] = origin+increment
            samples.append(float(covariance(k,x,x).sum()))
    with torch.no_grad():
        k.theta[5,2] = origin
    numeric = (samples[1]-samples[0])/2e-6
    assert np.isclose(analytic,numeric,rtol=1e-5,atol=1e-6), (analytic,numeric)
    assert all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in k.parameters())
    c12 = encode_features(codes[:24],'P_B')
    assert np.array_equal(c12,np.asarray(list('ACGU'))[codes[:24]].astype(object))
    from sklearn.preprocessing import OrdinalEncoder
    train = np.asarray([['A']*12,['C']*12,['G']*12],dtype=object)
    encoder = OrdinalEncoder(handle_unknown='use_encoded_value',unknown_value=np.nan).fit(train)
    before = [v.copy() for v in encoder.categories_]
    unseen = encoder.transform(np.asarray([['U']*12],dtype=object))
    assert np.isnan(unseen).all() and all(np.array_equal(a,b) for a,b in zip(before,encoder.categories_))
    spec = plan['TabPFN']
    sys.path.insert(0,str(__import__('pathlib').Path(plan['identity_root'])/spec['source_path']/'src'))
    import tabpfn
    assert metadata.version('tabpfn')=='9.0.0'
    assert str(__import__('pathlib').Path(plan['identity_root'])/spec['source_path']) in tabpfn.__file__
    from epik.kernel import JengaKernel,ConnectednessKernel
    write(OUT/'official_kernel_source.json',dict(epik_revision=plan['epik_revision'],
        JengaKernel=inspect.getsource(JengaKernel),ConnectednessKernel=inspect.getsource(ConnectednessKernel)))
    result = dict(status='PASS',units_checked=90,repeat_partitions_checked=3,
        query_sizes=plan['query_sizes'],synthetic_training_rows=plan['synthetic_training_rows'],
        initial_covariance_max_abs_difference=init_error,site_formula_max_abs_difference=formula_error,
        gradient_analytic=analytic,gradient_finite_difference=numeric,
        finite_kernel_gradient=True,C12_mapping='ACGU',legal_unknown_encoding='NaN; final prediction must be finite',
        R_labels_read=False,model_contexts_added=0,model_predictions_added=0,
        python=sys.executable,torch=torch.__version__,tabpfn=metadata.version('tabpfn'),
        wall_seconds=time.perf_counter()-start,CPU_seconds=time.process_time()-cpu)
    write(OUT/'cpu_acceptance.json',result)
    print(result)


if __name__=='__main__':
    main()
