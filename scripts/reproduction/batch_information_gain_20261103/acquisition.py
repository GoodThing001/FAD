"""Conditional variance reduction and LCMD on a shared train-conditioned kernel."""
import time
import numpy as np
from .common import derived, write

PARAMETERS = {'landmarks': 256, 'hamming_length': 3., 'response_length': 1.,
              'sequence_weight': .5, 'noise_variance': .1, 'eigenvalue_floor': 1e-10}


def kernel(a, b, pa, pb, label_scale):
    distance = np.count_nonzero(a[:, None, :] != b[None, :, :], axis=2)
    response = (pa[:, None]-pb[None, :])/label_scale
    return .5*np.exp(-distance/3.)+.5*np.exp(-.5*response**2)


def represent(known, pool, reference, known_prediction, pool_prediction,
              reference_prediction, known_labels, seed, folder=None):
    """Only L labels are accepted. Neither U nor H outcomes enter this API."""
    known, pool, reference = [np.asarray(x, dtype=np.uint8) for x in [known, pool, reference]]
    all_codes = np.concatenate([known, pool])
    all_pred = np.concatenate([known_prediction, pool_prediction]).astype(float)
    scale = float(np.std(known_labels))
    assert scale > 0 and np.isfinite(all_pred).all()
    landmark = np.sort(np.random.default_rng(derived(seed, 31)).choice(len(all_codes), min(256, len(all_codes)), replace=False))
    land, lp = all_codes[landmark], all_pred[landmark]
    gram = kernel(land, land, lp, lp, scale)
    eigenvalues, eigenvectors = np.linalg.eigh(gram)
    inverse_root = eigenvectors/np.sqrt(np.maximum(eigenvalues, 1e-10))[None, :]
    def project(codes, prediction):
        parts = []
        for start in range(0, len(codes), 2048):
            parts.append(kernel(codes[start:start+2048], land, np.asarray(prediction)[start:start+2048], lp, scale)@inverse_root)
        return np.concatenate(parts)
    L = project(known, known_prediction)
    U = project(pool, pool_prediction)
    R = project(reference, reference_prediction)
    C = np.linalg.inv(np.eye(L.shape[1])+L.T@L/.1)
    C = (C+C.T)/2
    if folder is not None:
        folder.mkdir(parents=True, exist_ok=False)
        np.savez_compressed(folder/'representation.npz', L=L, U=U, reference=R, covariance=C,
                            landmark_indices=landmark, eigenvalues=eigenvalues, inverse_root=inverse_root,
                            label_scale=scale, known_codes=known, pool_codes=pool, reference_codes=reference,
                            known_prediction=known_prediction, pool_prediction=pool_prediction,
                            reference_prediction=reference_prediction)
        write(folder/'parameters.json', PARAMETERS)
    return L, U, R, C


def ivr(U, reference, C, budget, tick=lambda: None):
    """Greedy exact trace reduction within the frozen finite-dimensional kernel."""
    U, reference, C = [np.asarray(x, dtype=np.float64) for x in [U, reference, C]]
    assert 0 <= budget <= len(U)
    W = U@C
    H = reference.T@reference/len(reference)
    variance = np.einsum('ij,ij->i', W, U)
    numerator = np.einsum('ij,ij->i', W@H, W)
    remaining = np.ones(len(U), dtype=bool)
    selected, trace = [], []
    objective = float(np.trace(C@H))
    for step in range(budget):
        if step % 50 == 0: tick()
        scores = np.maximum(numerator, 0)/(.1+np.maximum(variance, 0))
        scores[~remaining] = -np.inf
        chosen = int(np.argmax(scores))
        v, n = float(variance[chosen]), float(numerator[chosen])
        denominator = .1+v
        row = W[chosen].copy()
        cross = W@U[chosen]
        mixed = W@(H@row)
        gain = n/denominator
        trace.append({'step': step+1, 'index': chosen, 'gain': gain, 'variance_before': v,
                      'objective_before': objective, 'objective_after': objective-gain})
        numerator -= 2*cross*mixed/denominator-cross**2*n/denominator**2
        variance -= cross**2/denominator
        W -= np.outer(cross, row)/denominator
        objective -= gain
        assert objective >= -1e-8 and np.isfinite(W).all()
        remaining[chosen] = False
        selected.append(chosen)
    return selected, trace


def lcmd(L, U, C, budget, tick=lambda: None):
    """LCMD-TP: largest sum-of-squared-distance cluster, then its farthest point."""
    assert 0 <= budget <= len(U)
    root = np.linalg.cholesky(C)
    L, U = L@root, U@root
    distance = np.full(len(U), np.inf)
    centers = np.zeros(len(U), dtype=int)
    def incorporate(center, ordinal):
        d = np.einsum('ij,ij->i', U-center, U-center)
        improve = d < distance
        centers[improve] = ordinal
        distance[improve] = d[improve]
    for i, center in enumerate(L): incorporate(center, i)
    remaining = np.ones(len(U), dtype=bool)
    selected, trace = [], []
    for step in range(budget):
        if step % 50 == 0: tick()
        mass = np.bincount(centers[remaining], weights=distance[remaining], minlength=len(L)+step)
        cluster = int(np.argmax(mass))
        candidates = np.flatnonzero(remaining & (centers == cluster))
        chosen = int(candidates[np.argmax(distance[candidates])]) if len(candidates) else int(np.flatnonzero(remaining)[0])
        trace.append({'step': step+1, 'index': chosen, 'cluster': cluster,
                      'cluster_mass': float(mass[cluster]), 'squared_distance': float(distance[chosen])})
        remaining[chosen] = False
        selected.append(chosen)
        incorporate(U[chosen], len(L)+step)
    return selected, trace


def choose(method, L, U, reference, C, budget, seed, prediction, tick=lambda: None):
    if method == 'IVR': return ivr(U, reference, C, budget, tick)
    if method == 'LCMD': return lcmd(L, U, C, budget, tick)
    if method == 'v2_R':
        return np.random.default_rng(derived(seed, 41)).choice(len(U), budget, replace=False).tolist(), []
    if method == 'greedy': return np.lexsort((np.arange(len(U)), prediction))[:budget].tolist(), []
    raise ValueError(method)
