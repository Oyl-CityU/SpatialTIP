"""EDM reference and proxy analysis helpers."""
import numpy as np


def smooth(prediction, neighbors):
    from spatial_smoothing import average_pool
    return average_pool(prediction, neighbors)


def proxy_labels(original_zero, dropout_votes, retained_votes):
    """Each adapter provides 3 aligned boolean votes; ambiguous stays unlabeled."""
    zero=np.asarray(original_zero,dtype=bool)
    drop=np.asarray(dropout_votes)
    keep=np.asarray(retained_votes)
    if drop.shape!=(3,*zero.shape) or keep.shape!=drop.shape:
        raise ValueError('Three aligned reference methods required')
    if drop.dtype!=bool or keep.dtype!=bool or (drop & keep).any():
        raise ValueError('Reference votes must be boolean and mutually exclusive')
    labels=np.full(zero.shape,-1,dtype=np.int8)
    labels[zero & keep.all(0)]=0
    labels[zero & drop.all(0)]=1
    return labels
