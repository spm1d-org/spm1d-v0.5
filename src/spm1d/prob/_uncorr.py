
'''
Uncorrected parametric probabilities.
'''

# Copyright (C) 2026  Todd Pataky

from .. geom import assemble_clusters
from . _results import InferenceResults1D
from . _general import p_corrected_dirn, z_corrected_dirn, p_point_in_region


def p_uncorrected(STAT, z, df):
    '''
    Upper-tail p values of ``z`` at each node.
    '''
    from scipy import stats as spstats
    if STAT=='T':
        return spstats.t.sf(z, df[1])
    elif STAT=='F':
        return spstats.f.sf(z, *df)
    elif STAT=='X2':
        return spstats.chi2.sf(z, df[1])
    elif STAT=='T2':
        p,m  = map(float,df)
        df_F = p, m - p + 1
        zz   = z * ( (m-p+1)/(p*m) )
        return spstats.f.sf(zz, *df_F)


def zc_uncorrected(STAT, alpha, df):
    '''
    Upper-tail critical value of the test statistic at ``alpha``.
    '''
    from scipy import stats as spstats
    if STAT=='T':
        return spstats.t.isf(alpha, df[1])
    elif STAT=='F':
        return spstats.f.isf(alpha, *df)
    elif STAT=='X2':
        return spstats.chi2.isf(alpha, df[1])
    elif STAT=='T2':
        p,m  = map(float,df)
        df_F = p, m - p + 1
        return spstats.f.isf(alpha, *df_F)


def uncorr(STAT, z, df, alpha=0.05, dirn=0, circular=False):
    '''
    Uncorrected inference on a 1D test statistic field.

    No correction for multiple comparisons (for comparison with corrected
    methods only).

    :Parameters:

    - *STAT* --- test statistic: ``'T'``, ``'F'``, ``'T2'`` or ``'X2'``
    - *z* --- (Q,) test statistic field (optionally masked)
    - *df* --- degrees of freedom as a two-element tuple
    - *alpha* --- Type I error rate (default 0.05)
    - *dirn* --- inference direction: 0 (two-tailed), +1 or -1 (one-tailed)
    - *circular* --- True for circular domains

    :Returns:

    - **InferenceResults1D** object

    :Example:

        Uncorrected inference on the t field of a one-sample t test.

        >>> import spm1d
        >>> import jikudata as jd
        >>> y = jd.SimulatedPataky2015b().y  # (10,101) array
        >>> t = spm1d.stats.ttest( y, 0 )
        >>> results = spm1d.prob.uncorr( 'T', t.z, t.df, alpha=0.05, dirn=1 )
        >>> print( round( results.zc, 3 ), results.h0reject )
        1.833 True

        The example datasets require the jiku-data package:
        ``pip install "spm1d[data]"``.
    '''
    _stats = ["T", "F", "T2", "X2"]
    if STAT not in _stats:
        from .. exceptions import SPM1DError
        raise SPM1DError( f'Unknown statistic: {STAT}. Must be one of: {_stats}' )
    if isinstance(dirn, bool) or (dirn not in (-1, 0, 1)):
        from .. exceptions import SPM1DError
        raise SPM1DError( f'"dirn" must be -1, 0 or 1, not {dirn!r}.' )
    if STAT != 'T':
        dirn = 1
    a        = 0.5 * alpha if (dirn==0) else alpha
    zc       = zc_uncorrected(STAT, a, df)
    p_set    = None
    clusters = assemble_clusters(z, zc, dirn=dirn, circular=circular)   # see bonf
    _z       = z_corrected_dirn(z, dirn)
    p_point  = p_uncorrected(STAT, _z, df)
    p_point  = p_corrected_dirn(p_point, dirn)
    p_point  = p_point_in_region(p_point, z)
    results  = InferenceResults1D( 'uncorr', STAT, z, alpha, df, dirn, zc, p_set, clusters, p_point, isparametric=True )
    return results
