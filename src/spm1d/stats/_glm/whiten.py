

'''
SPM12 whitening approach to covariance correction (spm_spm.m). Not used by
default.
'''

# Copyright (C) 2026  Todd Pataky


import numpy as np


#  Relative singular-value cutoff, matching la.orth and GLM._RCOND.
_RANK_TOL = 1.0e-07


__all__ = ['psd_eigh', 'inv_sqrtm', 'whiten_fit', 'WhiteningDiagnostics']


SPM_W_THRESHOLD = 1e-6


class WhiteningDiagnostics(object):
    '''Positive semi-definiteness policy effects on V.'''

    def __init__(self, w_raw, w_used, psd, rank_used, relerr, wvw_offset):
        self.eig_min_raw  = float( w_raw.min() )
        self.eig_max_raw  = float( w_raw.max() )
        self.n_negative   = int( (w_raw < 0).sum() )
        self.neg_mass     = float( -w_raw[w_raw < 0].sum() )  # Frobenius change
        self.psd          = psd
        self.rank_used    = int( rank_used )
        self.n            = int( w_raw.size )
        self.relerr       = float( relerr )       # ||V_used - V|| / ||V||
        self.wvw_offset   = float( wvw_offset )   # ||W V W' - I|| / sqrt(n)

    def __repr__(self):
        return ('WhiteningDiagnostics(psd=%r, eig_min_raw=%.4g, n_negative=%d/%d, '
                'rank_used=%d, relerr=%.4g, ||WVW\'-I||/sqrt(n)=%.4g)'
                % (self.psd, self.eig_min_raw, self.n_negative, self.n,
                   self.rank_used, self.relerr, self.wvw_offset))


def psd_eigh(V, psd='clip', tol=1e-10):
    '''
    Eigendecomposition of V with the chosen positive semi-definiteness policy.
    Returns (w, U, w_raw).
    '''
    V      = np.asarray(V, dtype=float)
    V      = 0.5 * (V + V.T)             # symmetrize, because V is a covariance
    w, U   = np.linalg.eigh(V)
    w_raw  = w.copy()
    wmax   = max( w.max(), 0.0 )
    if psd == 'clip':
        w = np.where(w > tol * wmax, w, 0.0)
    elif psd == 'ridge':
        w = np.maximum(w, tol * wmax) if (wmax > 0) else np.abs(w)
    elif psd == 'abs':
        w = np.abs(w)
        w = np.where(w > tol * max(w.max(), 0.0), w, 0.0)
    elif psd == 'none':
        if w.min() <= tol * wmax:
            from ... exceptions import SPM1DInternalError
            raise SPM1DInternalError(
                'V is not positive definite (min eigenvalue %.4g against max '
                '%.4g). W = V**-0.5 is therefore undefined. This is expected for a '
                'repeated-measures design: the subject-constant component of '
                'the within-subject covariance is confounded with the fixed '
                'subject effect and is therefore not identifiable. Choose a psd '
                'policy ("clip", "ridge") to say what V should be.'
                % (w.min(), wmax) )
    else:
        from ... exceptions import SPM1DInternalError
        raise SPM1DInternalError('unknown psd policy %r. Expected one of '
                         '"clip", "ridge", "abs", "none"' % (psd,))
    return w, U, w_raw


def inv_sqrtm(V, psd='clip', tol=1e-10, threshold=False, return_diagnostics=False):
    '''
    Whitening matrix W with W W' = pinv(V).

    :Parameters:

    - *V* --- (n,n) estimated covariance
    - *psd* --- "clip", "ridge", "abs" or "none"
    - *threshold* --- zero small entries of W as in spm_spm.m
    '''
    w, U, w_raw = psd_eigh(V, psd=psd, tol=tol)
    keep        = w > 0
    winv        = np.zeros_like(w)
    winv[keep]  = w[keep] ** -0.5
    W           = (U * winv) @ U.T
    if threshold:
        W = W * (np.abs(W) > SPM_W_THRESHOLD)
    if not return_diagnostics:
        return W
    V      = 0.5 * (np.asarray(V, dtype=float) + np.asarray(V, dtype=float).T)
    Vused  = (U * w) @ U.T
    nrm    = np.linalg.norm(V)
    relerr = np.linalg.norm(Vused - V) / nrm  if (nrm > 0) else 0.0
    WVW    = W @ V @ W.T
    n      = V.shape[0]
    off    = np.linalg.norm(WVW - np.eye(n)) / np.sqrt(n)
    return W, WhiteningDiagnostics(w_raw, w, psd, keep.sum(), relerr, off)


def whiten_fit(y, X, V, psd='clip', tol=1e-10, threshold=False):
    '''
    Fit the whitened model W y = W X b + W e. Returns a dictionary.
    '''
    y            = np.asarray(y, dtype=float)
    X            = np.asarray(X, dtype=float)
    W, diag      = inv_sqrtm(V, psd=psd, tol=tol, threshold=threshold,
                             return_diagnostics=True)
    Xw           = W @ X
    yw           = W @ y  if (y.ndim == 2) else W @ y.reshape(-1, 1)
    #  Xw is rank deficient wherever X is. _RANK_TOL matches la.orth and
    #  GLM._RCOND.
    Xwi          = np.linalg.pinv( Xw, rcond=_RANK_TOL )
    b            = Xwi @ yw
    e            = yw - Xw @ b
    sse          = (e ** 2).sum(axis=0)
    Vw           = W @ (0.5 * (V + V.T)) @ W.T
    return dict(W=W, Xw=Xw, Xwi=Xwi, yw=yw, b=b, e=e, sse=sse, Vw=Vw, diag=diag)
