'''
Linear algebra utilities shared by the design and statistics layers.
'''

# Copyright (C) 2026  Todd Pataky

from math import exp,inf
import numpy as np
from scipy.linalg import svd


def orth(X, tol=1.0e-07):
    """
    From nipy.reml:
    https://github.com/nipy/nipy/blob/main/nipy/modalities/fmri/spm/reml.py
    
    Compute orthonormal basis for the column span of X.

    Rank is determined by zeroing all singular values, u, less
    than or equal to tol*u.max().

    INPUTS:
        X  : n-by-p matrix

    OUTPUTS:
        B  : n-by-rank(X) matrix with orthonormal columns spanning
              the column rank of X
    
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

    B, u,_ = np.linalg.svd(X, full_matrices=False)
    n      = np.greater(u, tol*u.max()).astype(np.int_).sum()
    return B[:,:n]


def rank(A, tol=None):
    '''
    Matrix rank. This is np.linalg.matrix_rank with a tolerance ten times
    larger.
    '''
    #  np.finfo rejects integer dtypes.
    M = np.asarray(A, dtype=float)
    S = np.linalg.svd(M, compute_uv=False)
    if tol is None:
        tol = 10 * S.max() * max(M.shape) * np.finfo(M.dtype).eps
    rnk = sum(S > tol)
    return rnk


def _rank_at(A, tol=1.0e-07):
    '''
    Matrix rank with the same relative tolerance as ``orth`` so that traceRV
    and traceMV agree on rank.
    '''
    s = np.linalg.svd(np.asarray(A, dtype=float), compute_uv=False)
    if (s.size == 0) or (s.max() == 0):
        return 0
    return int( (s > tol * s.max()).sum() )


def traceMV(V, X, c):
    '''
    Traces for the effective F degrees of freedom following spm_SpUtil.m in
    SPM12.

    Translated from SPM12 spm_SpUtil.m:
    Copyright (C) 2008 Wellcome Trust Centre for Neuroimaging
    Andrew Holmes Jean-Baptiste Poline
    '''
    X           = np.asarray(X, dtype=float)
    c           = np.asarray(c, dtype=float)
    if c.ndim == 1:
        c       = c.reshape(-1, 1)
    #  With full matrices "diag(1/ds) @ vt" fails when p > n.
    u,ds,vt     = np.linalg.svd(X, full_matrices=False)
    r           = _rank_at(X)
    if r == 0:
        return 0.0, 0.0
    #  np.linalg.svd returns V transposed; "v' * c" is vt @ c
    ukX1o       = (vt[:r].T / ds[:r]).T @ c
    X1o         = u[:, :r] @ ukX1o
    r1          = _rank_at(X1o)
    if r1 == 0:
        return 0.0, 0.0
    u1          = np.linalg.svd(X1o, full_matrices=False)[0][:, :r1]
    Vu          = V @ u1
    trMV        = float( (u1 * Vu).sum() )
    trMVMV      = float( np.linalg.norm(u1.T@Vu,  ord='fro')**2 )
    return trMV, trMVMV


def traceRV(V, X):
    '''
    Translated from SPM12 spm_SpUtil.m:
    Copyright (C) 2008 Wellcome Trust Centre for Neuroimaging
    Andrew Holmes Jean-Baptiste Poline
    '''
    # orth truncates to rank(X) columns; np.linalg.qr(X)[0] does not.
    u       = orth(X)
    Vu      = V @ u
    trV     = np.trace(V)
    trRVRV  = np.linalg.norm(V,  ord='fro')**2
    trRVRV -= 2*np.linalg.norm(Vu, ord='fro')**2
    trRVRV += np.linalg.norm(u.T @ Vu, ord='fro')**2
    trMV    = np.sum(  u * Vu  )  # element-wise multiplication as in spm8/spm_SpUtil.m line 550
    trRV    = trV - trMV
    return trRV, trRVRV
    
    
def spm_inv(A, tol=None):
    '''
    Regularized inverse following spm_inv.m in SPM12. It tolerates singular
    matrices which can arise during ReML iterations.

    Translated from SPM12 spm_inv.m:
    Copyright (C) 2008 Wellcome Trust Centre for Neuroimaging
    Karl Friston
    '''
    A       = np.asarray(A, dtype=float)
    m,n     = A.shape
    if tol is None:
        tol = max( np.spacing( np.linalg.norm(A, np.inf) ) * max(m,n), exp(-32) )
    return np.linalg.inv( A + np.eye(m,n) * tol )


def spm_pinv(A, tol=None):
    '''
    Pseudo-inverse following spm_pinv.m in SPM12: ridge-regularized
    normal-equation inverse. The SVD is used only for non-finite inverse or
    when ``tol`` is specified.

    Translated from SPM12 spm_pinv.m:
    Copyright (C) 2008 Wellcome Trust Centre for Neuroimaging
    Karl Friston
    '''
    A       = np.asarray(A, dtype=float)
    m,n     = A.shape
    if A.size == 0:
        return np.zeros((n,m))
    if tol is None:
        #  Overflow allowed. Check for non-finite result:
        with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
            X = spm_inv( A.T @ A )
        if np.all( np.isfinite(X) ):
            return X @ A.T
    u,s,vt  = np.linalg.svd(A, full_matrices=False)
    if tol is None:
        tol = max(m,n) * np.spacing( s.max() )
    r       = int( (np.abs(s) > tol).sum() )
    if r == 0:
        return np.zeros((n,m))
    return vt[:r].T @ np.diag( 1.0/s[:r] ) @ u[:,:r].T


def spm_logdet(A):
    '''
    Log determinant that stays finite for singular matrices following
    spm_logdet.m in SPM12.

    Translated from SPM12 spm_logdet.m:
    Copyright (C) 2008-2013 Wellcome Trust Centre for Neuroimaging
    Karl Friston and Ged Ridgway
    '''
    A   = np.asarray(A, dtype=float)
    i   = np.diag(A) != 0
    A   = A[np.ix_(i,i)]
    if A.size == 0:
        return 0.0
    s   = np.linalg.svd(A, compute_uv=False)
    TOL = 1e-16
    s   = s[ (s > TOL) & (s < 1/TOL) ]
    return float( np.log(s).sum() ) if s.size else 0.0


def _spm_dx(dfdx, f, t=inf):
    """
    Regularized ascent step following spm_dx.m in SPM12:

        dx(t) = ( expm(dfdx*t) - I ) * inv(dfdx) * f

    The step tends to the Gauss-Newton step as t grows and stays bounded when
    dfdx is singular.

    Translated from SPM12 spm_dx.m:
    Copyright (C) 2008 Wellcome Trust Centre for Neuroimaging
    Karl Friston
    """
    from scipy.linalg import expm
    f    = np.asarray(f, dtype=float).ravel()
    n    = f.size
    if np.ndim(t) == 0:
        tt   = np.exp( t - spm_logdet(dfdx) / n )
        T    = tt * np.eye( n )
        tmin = tt
    else:
        d    = np.exp( np.asarray(t, dtype=float) - np.log(np.abs(np.diagonal(-dfdx))) )
        T    = np.diag( d )
        tmin = d.min()
    if tmin > exp(16):
        #  spm_dx.m uses the ridge-regularized spm_pinv. The ReML Hessian is
        #  rank deficient.
        return -spm_pinv( dfdx ) @ f
    a   = np.vstack( [T@f,  (T @ dfdx).T] ).T
    a   = np.vstack(  [np.zeros((1,a.shape[1])), a]  )
    return np.real(  expm( a )[1:, 0]  )


def _spm_dx_sc(dfdx, f, t=inf):
    # The t > exp(16) branch is the pseudo-inverse as in _spm_dx.
    return _spm_dx(dfdx, f, t)
    

def _spm_en(a):
    '''
    Euclidean normalization
    
    Translated from SPM12 spm_en.m:
    Copyright (C) 2008 Wellcome Trust Centre for Neuroimaging
    Karl Friston
    '''
    return a / np.linalg.norm(a, axis=0)

def _spm_svd(X, u=1e-6, t=0):
    '''
    Translated from SPM12 spm_svd.m:
    Copyright (C) 1994-2011 Wellcome Trust Centre for Neuroimaging
    Karl Friston
    '''
    # Same results as the orth function above (from NiPy).
    v,s,_ = svd( X.T @ X , full_matrices=False, lapack_driver='gesvd')
    i     = np.logical_and(   ( s / s.mean() ) >= u  ,  s >= u   )
    v     = v[:,i]
    u     = _spm_en( X @ v )
    return u