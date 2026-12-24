"""Objective function for over-time calibration against the ABM-TTM (paper Eq. 12)."""
import numpy as np

from .model import FREE, PRIOR, load_reference, snapshots, snapshots_qss

REF = load_reference()
FP_ABM = REF['fp_f'].to_numpy()
CONT_ABM = REF['cont_f'].to_numpy()
# Normalization scales: mean ABM Action fraction over 2006-2021 (2001 is zero)
# and mean ABM Contemplation fraction over 2001-2021.
S_FP = FP_ABM[1:].mean()
S_CONT = CONT_ABM.mean()


def misfit(fp, co, normalized=True):
    if normalized:
        return float(np.sum(((fp - FP_ABM) / S_FP) ** 2) + np.sum(((co - CONT_ABM) / S_CONT) ** 2))
    return float(np.sum((fp - FP_ABM) ** 2) + np.sum((co - CONT_ABM) ** 2))


def J_of(p, normalized=True):
    try:
        fp, co = snapshots(p)
        return misfit(fp, co, normalized)
    except Exception:
        return 1e10


def J_qss(p, normalized=True):
    try:
        fp, co = snapshots_qss(p)
        return misfit(fp, co, normalized)
    except Exception:
        return 1e10


def params_from(x_log, fixed=None, names=FREE):
    """Parameter dictionary from log-values of `names`, on top of PRIOR and `fixed`."""
    p = dict(PRIOR)
    p.update(fixed or {})
    p.update(dict(zip(names, np.exp(np.asarray(x_log, float)))))
    return p


def J(x_log):
    return J_of(params_from(x_log))
