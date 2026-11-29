'''
Bayesian model reduction for the ReML covariance components. Ported from
spm_log_evidence_reduce.m (SPM12, Karl Friston).
'''

# Copyright (C) 2026  Todd Pataky

import numpy as np
from ... _la import _spm_svd, spm_inv, spm_logdet


def log_evidence_reduce(qE, qC, pE, pC, rE, rC, tol=1.0e-8):
    '''
    Log evidence of a reduced model following spm_log_evidence_reduce.m.

    Translated from SPM12 spm_log_evidence_reduce.m:
    Copyright (C) 2015 Wellcome Trust Centre for Neuroimaging
    Karl Friston
    '''
    qE   = np.asarray(qE, dtype=float).ravel()
    pE   = np.asarray(pE, dtype=float).ravel()
    rE   = np.asarray(rE, dtype=float).ravel()
    qC   = np.asarray(qC, dtype=float)
    pC   = np.asarray(pC, dtype=float)
    rC   = np.asarray(rC, dtype=float)
    rE0  = rE.copy()                      # spm_log_evidence_reduce.m's "RE"

    # remove the a priori null space
    U    = _spm_svd( pC, 1e-6 )
    if U.size == 0:                       # a prior with no range left
        return -np.inf, rE0, np.zeros_like(rC)
    qEu  = U.T @ qE
    pEu  = U.T @ pE
    rEu  = U.T @ rE
    qCu  = U.T @ qC @ U
    pCu  = U.T @ pC @ U
    rCu  = U.T @ rC @ U

    qP   = spm_inv( qCu, tol )
    pP   = spm_inv( pCu, tol )
    rP   = spm_inv( rCu, tol )
    sP   = qP + rP - pP
    sC   = spm_inv( sP, tol )
    pCi  = spm_inv( pP, tol )
    sEn  = qP @ qEu  +  rP @ rEu  -  pP @ pEu     # natural parameter rather than a mean

    F    = spm_logdet( rP @ qP @ sC @ pCi )  \
           - ( qEu @ qP @ qEu  +  rEu @ rP @ rEu  -  pEu @ pP @ pEu  -  sEn @ sC @ sEn )
    F    = 0.5 * float( F )

    # restore the full conditional density
    sEr  = sC @ sEn
    sE   = U @ sEr  +  rE0  -  U @ ( U.T @ rE0 )
    sCf  = U @ sC @ U.T
    return F, sE, sCf


def reduce_components(h, Ph, hE, hP, threshold=2.0):
    '''
    Remove unnecessary covariance components following spm_reml.m. Returns
    retained component indices.

    Translated from SPM12 spm_reml.m:
    Copyright (C) 2002-2017 Wellcome Trust Centre for Neuroimaging
    John Ashburner & Karl Friston
    '''
    m    = len(h)
    hE   = np.asarray(hE, dtype=float).ravel()
    qE   = np.asarray(h,  dtype=float).ravel()
    pC   = spm_inv( np.asarray(hP, dtype=float) )
    qC   = spm_inv( np.asarray(Ph, dtype=float) )
    keep = []
    for i in range(m):
        rC          = pC.copy()
        rC[i,:]     = 0
        rC[:,i]     = 0
        F, sE, sC   = log_evidence_reduce( qE, qC, hE, pC, hE, rC )
        if F > threshold:
            qE, qC, pC = sE, sC, rC
        else:
            keep.append( i )
    return keep
