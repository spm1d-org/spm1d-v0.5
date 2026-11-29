'''
Shared support for the zc_perm tests.
'''

import numpy as np


ALPHA  = 0.05
K      = 3.0
NBOOT  = 400


def permutation_pdf(spm, nperm, dim):
    '''
    Permutation distribution of the statistic (0D) or of the field maximum
    (1D).
    '''
    from spm1d.prob._perm.permuters import get_permuter
    permuter = get_permuter( spm._testname, dim )( *spm._args.args )
    permuter.build_pdf( nperm )
    return np.asarray( permuter.Z, dtype=float )


def perm_zc_se(spm, nperm, dim, alpha=ALPHA, nboot=NBOOT, seed=0):
    '''Bootstrap standard error of the permutation critical threshold.'''
    if nperm == -1:
        return 0.0
    Z    = permutation_pdf(spm, nperm, dim)
    n    = Z.size
    if n < 20:
        return 0.0
    rs   = np.random.RandomState( seed )
    q    = np.percentile( Z[ rs.randint(0, n, size=(nboot, n)) ],
                          100*(1-alpha), axis=1, method='midpoint' )
    return float( q.std(ddof=1) )


def assert_zc_close(_spm, spm, snpm, nperm, dim, rtol, alpha=ALPHA):
    '''
    _spm  the un-inferred SPM (carries testname and the input arguments)
    spm   the parametric inference result
    snpm  the permutation inference result
    '''
    se  = perm_zc_se(_spm, nperm, dim, alpha)
    tol = rtol * abs(spm.zc) + K * se
    d   = abs( snpm.zc - spm.zc )
    msg = ('zc_param = %.4f, zc_perm = %.4f, |diff| = %.4f (%.2f%%) > tol = %.4f '
           '= %.3f*%.4f + %g*%.4f   (rtol term %.4f, %g*SE term %.4f)'
           %(spm.zc, snpm.zc, d, 100*d/abs(spm.zc), tol, rtol, abs(spm.zc), K, se,
             rtol*abs(spm.zc), K, K*se))
    assert d <= tol, msg
