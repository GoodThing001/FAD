"""Draft extraction orchestration for explicitly supplied, frozen backends.

The actual torch/fairseq loaders and their numerical compatibility remain
unmeasured. This module has no downloader, checkpoint reader or CLI.
"""
import numpy as np
from .readouts import (masked_inputs,mli_from_logits,ernie_tokens,ernie_input_prior,
                       ernie_attention_pairs,ERNIE_LAYER_INDEX,ERNIE_HEAD_INDEX)

STATUS = "DRAFT_FOR_REVIEW_NO_RUN"


def compact_mli(sequence, supplied_logits_function, batch_size):
    """Backend: int64 (batch,151) -> raw float logits (batch,151,25).

    The caller supplies the pinned official BERT in eval/inference mode.
    Batch size is a resource choice, never an outer-test-score choice.
    """
    if batch_size not in (1,2,4,8):
        raise ValueError("The proposed feasibility batch sizes are 1,2,4,8")
    masked = masked_inputs(sequence)
    batches = [np.asarray(supplied_logits_function(masked[start:start+batch_size]))
               for start in range(0,78,batch_size)]
    feature = mli_from_logits(sequence,np.concatenate(batches,axis=0))
    return feature,{"logical_masked_inputs":78,"backend_batch_calls":len(batches)}


def compact_ernie(sequence,supplied_selected_map_function):
    """Backend: tokens, prior, layer, head -> selected raw (151,151) logit map.

    The caller converts the provided arrays to one_d [1,151] and two_d
    [1,151,151,1] before the fixed ErnieRNAOnestage call. All 12 layers and
    heads still execute; only the readout is restricted.
    """
    raw = supplied_selected_map_function(ernie_tokens(sequence),ernie_input_prior(sequence),
                                        ERNIE_LAYER_INDEX,ERNIE_HEAD_INDEX)
    return ernie_attention_pairs(raw),{"logical_full_sequence_inputs":1,"backend_calls":1}
