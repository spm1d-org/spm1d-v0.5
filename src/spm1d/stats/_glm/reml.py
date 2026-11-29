'''
ReML estimation of covariance hyperparameters. nipy code in reml_nipy is
subject to a BSD license (see reml_nipy).
'''

# Copyright (C) 2026  Todd Pataky


from math import exp
import numpy as np
from ... _la import orth, _spm_svd, _spm_dx, _spm_dx_sc, spm_inv
from . bmr import reduce_components
from ... util._dec import spm1d_timer


@spm1d_timer
def reml(YY, X, Q, N=1, K=128, penalty_cov=np.exp(-32), penalty_mean=0, psd_guard=True):
    """
    ReML estimate of covariance components. Returns (V, h). ``psd_guard``
    applies the spm_reml.m positive semi-definiteness check.
    """
    V,h,_Ph = _reml(YY, X, Q, N=N, K=K, penalty_cov=penalty_cov,
                    penalty_mean=penalty_mean, psd_guard=psd_guard)
    return V, h


def _reml(YY, X, Q, N=1, K=128, penalty_cov=np.exp(-32), penalty_mean=0, _t=4.0, _depth=0, psd_guard=True):
    '''
    Translated from SPM12 spm_reml.m:
    Copyright (C) 2002-2017 Wellcome Trust Centre for Neuroimaging
    John Ashburner & Karl Friston
    '''
    sigma      = YY
    design     = X
    components = Q
    n          = N
    niter      = K
    _pc0       = penalty_cov    # scalar form, retained for the divergence restart
    t          = _t             # Fisher scoring regularization (spm_reml.m default 4)

    """
    Modified from nipy.reml:
    https://github.com/nipy/nipy/blob/main/nipy/modalities/fmri/spm/reml.py

    Adapted from spm_reml.m

    ReML estimation of covariance components from sigma using design matrix.

    INPUTS:
        sigma        :  m-by-m covariance matrix
        components   :  q-by-m-by-m array of variance components
                        mean of sigma is modeled as a some over components[i]
        design       :  m-by-p design matrix whose effect is to be removed for
                        ReML. If None, no effect removed (???)
        n            :  degrees of freedom of sigma
        penalty_cov  :  quadratic penalty to be applied in Fisher algorithm.
                        If the value is a float, f, the penalty is
                        f * identity(m). If the value is a 1d array, this is
                        the diagonal of the penalty.
        penalty_mean :  mean of quadratic penalty to be applied in Fisher
                        algorithm. If the value is a float, f, the location
                        is f * np.ones(m).


    OUTPUTS:
        C            :  estimated mean of sigma
        h            :  array of length q representing coefficients
                        of variance components
        cov_h        :  estimated covariance matrix of h

    Copyright (c) 2006-2024, NIPY Developers
    All rights reserved.

    Redistribution and use in source and binary forms, with or without
    modification, are permitted provided that the following conditions are
    met:

        * Redistributions of source code must retain the above copyright
           notice, this list of conditions and the following disclaimer.

        * Redistributions in binary form must reproduce the above
           copyright notice, this list of conditions and the following
           disclaimer in the documentation and/or other materials provided
           with the distribution.

        * Neither the name of the NIPY Developers nor the names of any
           contributors may be used to endorse or promote products derived
           from this software without specific prior written permission.

    THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
    "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
    LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
    A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
    OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
    SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
    LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
    DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
    THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
    (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
    OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
    """

    # initialize coefficient, gradient, Hessian

    Q = np.asarray(components)
    PQ = np.zeros(Q.shape)

    q = Q.shape[0]
    m = Q.shape[1]

    # coefficient
    h = np.array([np.diag(Q[i]).mean() for i in range(q)])


    C = np.sum([h[i] * Q[i] for i in range(Q.shape[0])], axis=0)

    # gradient in Fisher algorithm

    dFdh = np.zeros(q)

    # Hessian in Fisher algorithm
    dFdhh = np.zeros((q,q))

    # penalty terms

    penalty_cov = np.asarray(penalty_cov)
    if penalty_cov.shape == ():
        penalty_cov = penalty_cov * np.identity(q)
    elif penalty_cov.shape == (q,):
        penalty_cov = np.diag(penalty_cov)

    penalty_mean = np.asarray(penalty_mean)
    if penalty_mean.shape == ():
        penalty_mean = np.ones(q) * penalty_mean

    # compute orthonormal basis of design space

    if design is not None:
        X = orth(design)
    else:
        X = None

    _iter = 0
    _F = np.inf

    while True:

        # Current estimate of mean parameter

        iC = spm_inv( C )

        # E-step, conditional covariance

        if X is not None:
            iCX = np.dot(iC, X)
            Cq = spm_inv(X.T @ iCX)
            P = iC - np.dot(iCX, np.dot(Cq, iCX.T))
        else:
            P = iC

        # M-step, ReML estimate of hyperparameters

        # Gradient dF/dh (first derivatives)
        # Expected curvature (second derivatives)

        U = np.identity(m) - np.dot(P, sigma) / n

        for i in range(q):
            PQ[i] = np.dot(P, Q[i])
            dFdh[i] = -(PQ[i] * U).sum() * n / 2

            for j in range(i+1):
                dFdhh[i,j] = -(PQ[i]*PQ[j]).sum() * n / 2
                dFdhh[j,i] = dFdhh[i,j]

        # enforce penalties

        dFdh  = dFdh  - np.dot(penalty_cov, h - penalty_mean)
        dFdhh = dFdhh - penalty_cov

        # Regularized Fisher scoring. spm_reml.m uses spm_dx(dFdhh,dFdh,{t})
        # rather than a plain solve because dFdhh is singular whenever the
        # covariance model is over-specified relative to the design.
        dh = _spm_dx(dFdhh, dFdh, t)
        h  = h + dh
        C  = np.sum([h[i] * Q[i] for i in range(Q.shape[0])], axis=0)

        # predicted change in F, regularized harder if F is increasing
        pF = float( (dFdh * dh).sum() )
        t  = max(t - 1, -8) if (pF > _F) else min(t + 0.25, 8)

        # near a phase transition. Start again with more precise priors
        if (not np.isfinite(pF)) or (np.abs(dh).max() > 1e6):
            if _depth < 8:
                return _reml(sigma, design, components, N=N, K=K,
                             penalty_cov=2*_pc0, penalty_mean=penalty_mean,
                             _t=t, _depth=_depth+1, psd_guard=psd_guard)
            break
        _F = pF

        if np.fabs(pF) < 1.0e-01:
            break

        _iter += 1
        if _iter >= niter:
            break

    # ---------------------------------------------------------------- guard
    # spm_reml.m does not accept the converged estimate unless it is a
    # covariance and the hyperparameters were identified:
    #
    #     ((min(eig(V)) < 0) || log(condest(Ph)) > 16) && t > -4
    #
    # For the repeated-measures designs the Fisher information is rank
    # deficient along the within-subject all-ones block. That block lies in
    # col(X). The drift never reaches the F statistic but does reach fit.V and
    # fit.h.
    Ph = -dFdhh
    if psd_guard and (_depth < 8):
        if _psd_guard_trips(C, Ph, t):
            keep = reduce_components(h, Ph, penalty_mean, penalty_cov)
            if 0 < len(keep) < q:
                Qk         = np.asarray( [Q[i] for i in keep] )
                Vk,hk,Phk  = _reml(sigma, design, Qk, N=N, K=K,
                                   penalty_cov=2*_pc0, penalty_mean=0,
                                   _t=t, _depth=_depth+1, psd_guard=psd_guard)
                # dropped components are replaced by the prior mean rather than
                # estimated as zero (see bmr.py)
                h              = np.zeros(q) + np.asarray(penalty_mean, dtype=float)
                h[keep]        = hk
                Ph             = np.array( penalty_cov, dtype=float )
                Ph[np.ix_(keep,keep)] = Phk
                C              = Vk
    return C, h, Ph


def _psd_guard_trips(V, Ph, t):
    """
    Positive semi-definiteness check of spm_reml.m. True rejects the estimate.
    """
    if t <= -4:
        return False
    try:
        indefinite = float( np.linalg.eigvalsh( 0.5*(V+V.T) ).min() ) < 0
    except np.linalg.LinAlgError:
        return True
    try:
        with np.errstate(divide='ignore', invalid='ignore'):
            c = np.linalg.cond( Ph, 1 )
    except np.linalg.LinAlgError:       # exactly singular
        c = np.inf
    unidentified = (not np.isfinite(c)) or (c <= 0) or (np.log(c) > 16)
    return bool( indefinite or unidentified )

    


def reml_sc(YY, X, Q, N=1, hE=-32, hC=256, A=True, K=128):
    '''
    Adapted from "spm_reml_sc.m" in SPM8.

    Translated from the SPM8 version of spm_reml_sc.m:
    Copyright (C) 2008 Wellcome Trust Centre for Neuroimaging
    Karl Friston
    '''
    n     = X.shape[0]
    m     = len(Q)
    h     = np.zeros(m)
    dh    = np.zeros(m)
    dFdh  = np.zeros(m)
    dFdhh = np.zeros((m,m))
    
    
    
    X     = _spm_svd( X )
    R     = np.eye(n) - X @ X.T

    
    if A:
        sY = np.trace( R @ YY ) / N / n
        YY = YY / sY
        sh = np.zeros(m)
        for i in range(m):
            sh[i] = np.trace( R @ Q[i] / n )
            Q[i]  = Q[i] / sh[i]
    else:
        sY = 1
        sh = 1


    hP = 1/256
    hE = hE * np.ones(m)
    hP = hP * np.eye(m)
    h  = hE if np.any( np.diag(hP) > exp(16) ) else h


    dF    = np.inf
    _as   = np.ones(m, dtype=bool)

    for k in range(K):
        C    = np.zeros( (n,n) )
        ind  = np.argwhere(_as).ravel()  # indexes the usable hyperprior weights, as the MATLAB "as" variable does
        for i in ind:
            C   += Q[i] * exp(h[i])

        iC   = np.linalg.inv(C + np.eye(n)/exp(32))
        iCX  = iC @ X
        Cq   = np.linalg.inv( X.T @ iCX )

        # Gradient dF/dh (first derivatives)
        P    = iC - iCX @ Cq @ iCX.T
        U    = np.eye(n) - P @ YY / N
        
        
        
        PQ = [None] * m
        for i in ind:
            PQ[i]   = P @ Q[i]
            dFdh[i] = -(PQ[i].T*U).sum()*N/2
            

        # Expected curvature E{dF/dhh} (second derivatives)
        for i in ind:
            for ii in ind:
                dFdhh[i,ii] = -(PQ[i].T*PQ[ii]).sum()*0.5*N
                dFdhh[ii,i] =  dFdhh[i,ii]
                
        

        _eh   = np.exp(h)[:,np.newaxis]
        dFdh  = (dFdh * _eh.T).ravel()
        dFdhh = dFdhh * ( _eh @ _eh.T )

        # add hyper-priors
        e     = h - hE
        dFdh -= hP @ e
        dFdhh -= hP

        dh    = _spm_dx_sc(dFdhh, dFdh) * exp( -(k+1)/(K/2) )

        h     = h + dh
        dF    = float( dFdh.T @ dh )

        # final covariance estimate (with missing data points)
        if dF < 0.01:
            break
        else:   # reduce number of components
            ind  = np.argwhere( h > -16 ).ravel()

    h  = sY * np.exp(h) / sh
    C  = sY * C
    return C,h


