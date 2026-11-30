"""Fixed sequence coordinates, mask schedule and compact pair readouts.

Definitions: NucleicBERT paper equations (3)-(4); ERNIE-RNA official
ErnieRNAOnestage i=12,j=5 pre-softmax cumulative attention score.
All functions operate on supplied arrays. No model or checkpoint is opened.
"""
from itertools import combinations
import numpy as np

STATUS = "DRAFT_FOR_REVIEW_NO_RUN"
POSITIONS = (115, 116, 117, 118, 119, 133, 134, 135, 136, 137, 138, 139)
PAIRS = tuple(combinations(range(12), 2))
PAIR_NAMES = tuple(f"{POSITIONS[i]}_{POSITIONS[j]}" for i, j in PAIRS)
NB_IDS = {"A": 6, "C": 8, "G": 11, "U": 20}
ERNIE_IDS = {"G": 4, "A": 5, "U": 6, "C": 7}
NB_MASK_ID = 2
ERNIE_LAYER_INDEX = 12
ERNIE_HEAD_INDEX = 5


def _sequence(sequence):
    sequence = sequence.upper()
    if len(sequence) != 149 or not set(sequence) <= set("ACGU"):
        raise ValueError("Expected a full 149nt A/C/G/U sequence")
    return sequence


def nucleicbert_tokens(sequence):
    """CLS=3, native tokens at indices 1..149, SEP=4 at index 150."""
    sequence = _sequence(sequence)
    return np.asarray([3, *(NB_IDS[x] for x in sequence), 4], dtype=np.int64)


def ernie_tokens(sequence):
    """CLS=0, native tokens at indices 1..149, EOS=2 at index 150."""
    sequence = _sequence(sequence)
    return np.asarray([0, *(ERNIE_IDS[x] for x in sequence), 2], dtype=np.int64)


def mask_schedule():
    """Twelve single masks followed by 66 unordered double masks.

    A zero-based token index equals the one-based sequence coordinate because
    CLS occupies token index zero. Double-mask logits supply both directions.
    """
    return tuple((p,) for p in POSITIONS) + tuple((POSITIONS[i], POSITIONS[j]) for i, j in PAIRS)


def masked_inputs(sequence):
    tokens = nucleicbert_tokens(sequence)
    result = np.repeat(tokens[None, :], 78, axis=0)
    for row, positions in enumerate(mask_schedule()):
        result[row, list(positions)] = NB_MASK_ID
    return result


def symmetric_mli(single_native_logp, double_native_logp):
    """Return signed raw MLI means for the 66 lexicographic position pairs.

    single_native_logp[i] is log p(x_i | x masked at i).
    double_native_logp[k] contains the two native log probabilities at pair k.
    There is no APC, absolute value, clipping or per-sequence quantile scaling.
    """
    single = np.asarray(single_native_logp, dtype=np.float64)
    double = np.asarray(double_native_logp, dtype=np.float64)
    if single.shape != (12,) or double.shape != (66, 2):
        raise ValueError("Expected single (12,) and double (66,2) native log probabilities")
    if not np.isfinite(single).all() or not np.isfinite(double).all():
        raise ValueError("Nonfinite native log probabilities")
    pairs = np.asarray(PAIRS)
    influence_j_to_i = single[pairs[:, 0]] - double[:, 0]
    influence_i_to_j = single[pairs[:, 1]] - double[:, 1]
    return ((influence_j_to_i + influence_i_to_j) / 2).astype(np.float32)


def mli_from_logits(sequence, logits):
    """Read supplied MLM logits in mask_schedule order, using all 25 tokens."""
    logits = np.asarray(logits, dtype=np.float64)
    if logits.shape != (78, 151, 25) or not np.isfinite(logits).all():
        raise ValueError("Expected finite (78,151,25) MLM logits")
    tokens = nucleicbert_tokens(sequence)
    stable = logits - logits.max(axis=-1, keepdims=True)
    logp = stable - np.log(np.exp(stable).sum(axis=-1, keepdims=True))
    single = np.asarray([logp[i, p, tokens[p]] for i, p in enumerate(POSITIONS)])
    double = np.asarray([[logp[12+k, POSITIONS[i], tokens[POSITIONS[i]]],
                          logp[12+k, POSITIONS[j], tokens[POSITIONS[j]]]] for k, (i, j) in enumerate(PAIRS)])
    return symmetric_mli(single, double)


def ernie_attention_pairs(selected_map):
    """Symmetrize the selected raw (151,151) cumulative logit map; read 66 pairs.

    The upstream call is ErnieRNAOnestage(..., return_attn_map=True, i=12,j=5).
    Values are model scores, not physical pairing probabilities. No softmax,
    sigmoid or E2Efold post-processing is applied by this readout.
    """
    raw = np.asarray(selected_map, dtype=np.float64)
    if raw.shape != (151, 151) or not np.isfinite(raw).all():
        raise ValueError("Expected a finite selected ERNIE-RNA map of shape (151,151)")
    return np.asarray([(raw[POSITIONS[i], POSITIONS[j]] + raw[POSITIONS[j], POSITIONS[i]])/2
                       for i, j in PAIRS], dtype=np.float32)


def ernie_raw_prior_pairs(sequence):
    """Mechanism control: direct base_range=1 AU=2,CG=3,GU=0.8 prior, 66 pairs."""
    sequence = _sequence(sequence)
    pair_score = {"AU": 2.0, "UA": 2.0, "CG": 3.0, "GC": 3.0, "GU": .8, "UG": .8}
    return np.asarray([pair_score.get(sequence[POSITIONS[i]-1]+sequence[POSITIONS[j]-1],0.0)
                       for i,j in PAIRS],dtype=np.float32)


def ernie_input_prior(sequence):
    """Official base_range=1 pair prior over all 151 tokens, including zero specials."""
    tokens = ernie_tokens(sequence)
    pair_score = {(5,6):2., (6,5):2., (4,7):3., (7,4):3., (4,6):.8, (6,4):.8}
    return np.asarray([[pair_score.get((int(a),int(b)),0.) for b in tokens] for a in tokens],dtype=np.float32)


def p12(sequence):
    sequence = _sequence(sequence)
    return np.eye(4,dtype=np.float32)[["ACGU".index(sequence[p-1]) for p in POSITIONS]].reshape(48)


def conditional_matrix(p12_rows, pair_rows):
    """Concatenate supplied aligned rows; fitting stays in fixed TabICL."""
    sequence = np.asarray(p12_rows,dtype=np.float32)
    pairs = np.asarray(pair_rows,dtype=np.float32)
    if sequence.ndim != 2 or sequence.shape[1] != 48 or pairs.shape != (len(sequence),66):
        raise ValueError("Expected aligned (n,48) P12 and (n,66) pair arrays")
    if not np.isfinite(sequence).all() or not np.isfinite(pairs).all():
        raise ValueError("Nonfinite representation values")
    return np.concatenate((sequence,pairs),axis=1)
