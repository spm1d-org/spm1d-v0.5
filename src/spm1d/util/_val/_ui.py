
# Copyright (C) 2026  Todd Pataky

import numpy as np
from .. _dec import spm1d_timer


'''
---- Convenience functions ----
'''

def _get_rng(J, Q=None, fwhm=None):
    if Q is None:
        rng = lambda: np.random.randn(J)
    else:
        from rft1d import randn1d
        rng = lambda: randn1d(J, Q, fwhm, pad=True)
    return rng


def _f_isf(alpha, df, Q=None, fwhm=None):
    if Q is None:
        from scipy.stats import f
        u = f.isf(alpha, *df)
    else:
        from rft1d import f
        u = f.isf(alpha, df, Q, fwhm)
    return u


def _t_isf(alpha, df, Q=None, fwhm=None):
    if Q is None:
        from scipy.stats import t
        u = t.isf(alpha, df)
    else:
        from rft1d import t
        u = t.isf(alpha, df, Q, fwhm)
    return u


'''
---- Main validation functions ----
'''


def val(fn, rng, alpha=0.05, valtype='h0', u=None, niter=1000, progress_bar=True, fwhm=None):
    '''
    False positive rate of a procedure on null data.

    :Parameters:

    - *fn* --- one-argument function that runs the procedure on a dataset and
      returns its SPM (or list of SPMs)
    - *rng* --- zero-argument function returning one random null dataset
    - *alpha* --- Type I error rate (default 0.05)
    - *valtype* --- ``'h0'`` (default) records the null hypothesis rejection
      decision of each dataset, ``'p'`` its p value and ``'z'`` its maximum
      test statistic
    - *u* --- critical threshold for ``valtype='z'`` (one value or one per
      contrast). Default None
    - *niter* --- number of datasets (default 1000)
    - *progress_bar* --- if True (default), show a progress bar
    - *fwhm* --- known smoothness of 1D null data used instead of an estimate
      (see **FPRValidator**). Default None for 0D data

    :Returns:

    - **FPRValidator** with results. ``fpr``: observed false positive rate.
      ``isvalid``: True when ``fpr`` lies within the alpha tolerance

    :Example:

        One-sample t test on 0D null data.

        >>> import numpy as np
        >>> import spm1d
        >>> fn  = lambda y: spm1d.stats.ttest( y, 0 )
        >>> rng = lambda: np.random.randn( 8 )
        >>> validator = spm1d.util._val.val( fn, rng, niter=200, progress_bar=False )
        >>> print( type( validator ).__name__ )
        FPRValidator
    '''
    from . _validators import FPRValidator
    val = FPRValidator(fn, rng, alpha=alpha, valtype=valtype, u=u, fwhm=fwhm)
    val.sim( niter=niter, progress_bar=progress_bar )
    return val


@spm1d_timer
def val_anova1(JJ, ss, Q=None, fwhm=None, valtype='h0', niter=1000, alpha=0.05, progress_bar=True, cov_model='unstructured'):
    '''
    False positive rate of ``spm1d.stats.anova1`` on null data.

    :Parameters:

    - *JJ* --- sequence of group sizes (one per group)
    - *ss* --- sequence of error standard deviations (one per group)

    - *Q* --- number of continuum nodes (default None for 0D data)
    - *fwhm* --- smoothness of the 1D null data in nodes (default None for 0D
      data)
    - *valtype* --- ``'h0'`` (default), ``'p'`` or ``'z'`` as in :func:`val`
    - *niter* --- number of datasets (default 1000)
    - *alpha* --- Type I error rate (default 0.05)
    - *progress_bar* --- if True (default), show a progress bar
    - *cov_model* --- covariance model passed to the procedure (default
      ``'unstructured'``). ``valtype='z'`` requires ``'iid'``

    :Returns:

    - **FPRValidator** with results (see :func:`val`)

    :Example:

        Three groups of eight with unequal variance (0D data).

        >>> import spm1d
        >>> validator = spm1d.util._val.val_anova1( [8, 8, 8], [1, 1, 2], niter=200, progress_bar=False )
        >>> print( type( validator ).__name__ )
        FPRValidator
    '''
    if valtype == 'z' and (cov_model != 'iid'):
        from ... exceptions import SPM1DError
        raise SPM1DError('"valtype" cannot be "z" unless cov_model="iid"')

    from ... stats import anova1
    A     = np.hstack([[i]*J for i,J in enumerate(JJ)])
    _rngs = [_get_rng(J, Q, fwhm)  for J in JJ]
    def rng():
        y = [s*_rng() for s,_rng in zip(ss,_rngs)]
        y = np.hstack(y) if (Q is None) else np.vstack(y)
        return y
    fn    = lambda y: anova1(y, A, cov_model=cov_model)
    df    = len(JJ)-1, A.size-len(JJ)
    u     = _f_isf(alpha, df, Q, fwhm)
    return val(fn, rng, alpha=alpha, valtype=valtype, u=u, niter=niter, progress_bar=progress_bar, fwhm=fwhm)


@spm1d_timer
def val_anova1rm(J, ss, Q=None, fwhm=None, valtype='h0', niter=1000, alpha=0.05, progress_bar=True, cov_model='unstructured'):
    '''
    False positive rate of ``spm1d.stats.anova1rm`` on null data.

    :Parameters:

    - *J* --- number of subjects
    - *ss* --- sequence of error standard deviations (one per condition)

    - *Q* --- number of continuum nodes (default None for 0D data)
    - *fwhm* --- smoothness of the 1D null data in nodes (default None for 0D
      data)
    - *valtype* --- ``'h0'`` (default), ``'p'`` or ``'z'`` as in :func:`val`
    - *niter* --- number of datasets (default 1000)
    - *alpha* --- Type I error rate (default 0.05)
    - *progress_bar* --- if True (default), show a progress bar
    - *cov_model* --- covariance model passed to the procedure (default
      ``'unstructured'``). ``valtype='z'`` requires ``'iid'``

    :Returns:

    - **FPRValidator** with results (see :func:`val`)

    :Example:

        Eight subjects and three conditions (0D data).

        >>> import spm1d
        >>> validator = spm1d.util._val.val_anova1rm( 8, [1, 1, 1], niter=200, progress_bar=False )
        >>> print( type( validator ).__name__ )
        FPRValidator
    '''
    if valtype == 'z' and (cov_model != 'iid'):
        from ... exceptions import SPM1DError
        raise SPM1DError('"valtype" cannot be "z" unless cov_model="iid"')

    from ... stats import anova1rm
    n     = len(ss)
    A     = np.hstack(   [ [i]*J for i in range(n) ]   )
    S     = np.hstack(   [ np.arange(J) ] * n   )
    _rngs = [_get_rng(J, Q, fwhm)]*n
    def rng():
        y = [s*_rng() for s,_rng in zip(ss,_rngs)]
        y = np.hstack(y) if (Q is None) else np.vstack(y)
        return y
    fn    = lambda y: anova1rm(y, A, S, cov_model=cov_model)
    df_w  = A.size - n
    df_b  = J - 1
    df_e  = df_w - df_b
    df    = n-1, df_e
    u     = _f_isf(alpha, df, Q, fwhm)
    return val(fn, rng, alpha=alpha, valtype=valtype, u=u, niter=niter, progress_bar=progress_bar, fwhm=fwhm)


@spm1d_timer
def val_anova2rm(J, ss, Q=None, fwhm=None, valtype='h0', niter=1000, alpha=0.05, progress_bar=True, cov_model='iid'):
    '''
    False positive rate of ``spm1d.stats.anova2rm`` on null data.

    Balanced nA x nB design with one observation per subject per cell. Each
    effect is tested against its own subject-by-factor error term.

    :Parameters:

    - *J* --- number of subjects
    - *ss* --- (nA,nB) array of error standard deviations (one per cell)

    - *Q* --- number of continuum nodes (default None for 0D data)
    - *fwhm* --- smoothness of the 1D null data in nodes (default None for 0D
      data)
    - *valtype* --- ``'h0'`` (default), ``'p'`` or ``'z'`` as in :func:`val`
    - *niter* --- number of datasets (default 1000)
    - *alpha* --- Type I error rate (default 0.05)
    - *progress_bar* --- if True (default), show a progress bar
    - *cov_model* --- covariance model passed to the procedure (``'iid'``:
      default and only model accepted by ``anova2rm``)

    :Returns:

    - **FPRValidator** with results (see :func:`val`)

    :Example:

        Eight subjects in a 2 x 2 design (0D data).

        >>> import spm1d
        >>> validator = spm1d.util._val.val_anova2rm( 8, [[1, 1], [1, 1]], niter=200, progress_bar=False )
        >>> print( type( validator ).__name__ )
        FPRValidator
    '''

    if valtype == 'z' and (cov_model != 'iid'):
        from ... exceptions import SPM1DError
        raise SPM1DError('"valtype" cannot be "z" unless cov_model="iid"')

    from ... stats import anova2rm
    ss     = np.asarray(ss)
    nA,nB  = ss.shape
    AA     = np.vstack([list(range(nA))  for i in range(nB)] ).T
    BB     = np.vstack([list(range(nB))  for i in range(nA)] )
    A      = np.hstack([[x]*J  for x in AA.ravel()])
    B      = np.hstack([[x]*J  for x in BB.ravel()])
    S      = np.array( list(range(J)) * nA * nB )
    _rngs  = [_get_rng(J, Q, fwhm)] * (nA * nB)
    def rng():
        y = [s*_rng()  for s,_rng in zip(ss.ravel(), _rngs)]
        y = np.hstack(y) if (Q is None) else np.vstack(y)
        return y
    fn     = lambda y: anova2rm(y, A, B, S, cov_model=cov_model)
    #  One stratum per effect matching the design. Each has (J-1) times the
    #  effect's own numerator df rather than one pooled (J-1)(nA*nB-1) shared
    #  by all three.
    dfA    = nA - 1,                (J - 1) * (nA - 1)
    dfB    = nB - 1,                (J - 1) * (nB - 1)
    dfAB   = (nA - 1) * (nB - 1),   (J - 1) * (nA - 1) * (nB - 1)
    uA     = _f_isf(alpha, dfA,  Q, fwhm)
    uB     = _f_isf(alpha, dfB,  Q, fwhm)
    uAB    = _f_isf(alpha, dfAB, Q, fwhm)
    return val(fn, rng, alpha=alpha, valtype=valtype, u=[uA,uB,uAB], niter=niter, progress_bar=progress_bar, fwhm=fwhm)


@spm1d_timer
def val_anova2(JJ, ss, Q=None, fwhm=None, valtype='h0', niter=1000, alpha=0.05, progress_bar=True, cov_model='unstructured'):

    # valtype='z' uses the unadjusted df, so it needs cov_model='iid'.
    '''
    False positive rate of ``spm1d.stats.anova2`` on null data.

    :Parameters:

    - *JJ* --- (nA,nB) array of cell sizes
    - *ss* --- (nA,nB) array of error standard deviations (one per cell)

    - *Q* --- number of continuum nodes (default None for 0D data)
    - *fwhm* --- smoothness of the 1D null data in nodes (default None for 0D
      data)
    - *valtype* --- ``'h0'`` (default), ``'p'`` or ``'z'`` as in :func:`val`
    - *niter* --- number of datasets (default 1000)
    - *alpha* --- Type I error rate (default 0.05)
    - *progress_bar* --- if True (default), show a progress bar
    - *cov_model* --- covariance model passed to the procedure (default
      ``'unstructured'``). ``valtype='z'`` requires ``'iid'``

    :Returns:

    - **FPRValidator** with results (see :func:`val`)

    :Example:

        A 2 x 2 design with five observations per cell (0D data).

        >>> import spm1d
        >>> validator = spm1d.util._val.val_anova2( [[5, 5], [5, 5]], [[1, 1], [1, 1]], niter=200, progress_bar=False )
        >>> print( type( validator ).__name__ )
        FPRValidator
    '''
    if valtype == 'z' and (cov_model != 'iid'):
        from ... exceptions import SPM1DError
        raise SPM1DError('"valtype" cannot be "z" unless cov_model="iid"')

    from ... stats import anova2
    JJ    = np.asarray(JJ)
    ss    = np.asarray(ss)
    nA,nB = JJ.shape
    AA    = np.vstack([list(range(nA))  for i in range(nB)] ).T
    BB    = np.vstack([list(range(nB))  for i in range(nA)] )
    A     = np.hstack([[x]*j  for x,j in zip(AA.ravel(), JJ.ravel())])
    B     = np.hstack([[x]*j  for x,j in zip(BB.ravel(), JJ.ravel())])
    df_a  = nA - 1
    df_b  = nB - 1
    df_ab = (nA - 1) * (nB - 1)
    df_e  = sum([j-1  for j in JJ.ravel()])
    dfA   = df_a, df_e
    dfB   = df_b, df_e
    dfAB  = df_ab, df_e
    _rngs = [_get_rng(J, Q, fwhm)  for J in JJ.ravel()]
    def rng():
        y = [s*_rng() for s,_rng in zip(ss.ravel(),_rngs)]
        y = np.hstack(y) if (Q is None) else np.vstack(y)
        return y
    fn    = lambda y: anova2(y, A, B, cov_model=cov_model)
    uA    = _f_isf(alpha, dfA,  Q, fwhm)
    uB    = _f_isf(alpha, dfB,  Q, fwhm)
    uAB   = _f_isf(alpha, dfAB, Q, fwhm)
    return val(fn, rng, alpha=alpha, valtype=valtype, u=[uA,uB,uAB], niter=niter, progress_bar=progress_bar, fwhm=fwhm)


@spm1d_timer
def val_regress(J, Q=None, fwhm=None, valtype='h0', niter=1000, alpha=0.05, progress_bar=True):
    '''
    False positive rate of ``spm1d.stats.regress`` on null data. Independent
    variable: ``numpy.linspace( 0, 1, J )``.

    :Parameters:

    - *J* --- number of observations

    - *Q* --- number of continuum nodes (default None for 0D data)
    - *fwhm* --- smoothness of the 1D null data in nodes (default None for 0D
      data)
    - *valtype* --- ``'h0'`` (default), ``'p'`` or ``'z'`` as in :func:`val`
    - *niter* --- number of datasets (default 1000)
    - *alpha* --- Type I error rate (default 0.05)
    - *progress_bar* --- if True (default), show a progress bar

    :Returns:

    - **FPRValidator** with results (see :func:`val`)

    :Example:

        Twelve observations (0D data).

        >>> import spm1d
        >>> validator = spm1d.util._val.val_regress( 12, niter=200, progress_bar=False )
        >>> print( type( validator ).__name__ )
        FPRValidator
    '''
    from ... stats import regress
    rng = _get_rng(J, Q, fwhm)
    x   = np.linspace(0, 1, J)
    fn  = lambda y: regress(y, x)
    u   = _t_isf(alpha, J-2, Q, fwhm)
    return val(fn, rng, alpha=alpha, valtype=valtype, u=u, niter=niter, progress_bar=progress_bar, fwhm=fwhm)


@spm1d_timer
def val_ttest(J, Q=None, fwhm=None, valtype='h0', niter=1000, alpha=0.05, progress_bar=True):
    '''
    False positive rate of ``spm1d.stats.ttest`` on null data.

    :Parameters:

    - *J* --- number of observations

    - *Q* --- number of continuum nodes (default None for 0D data)
    - *fwhm* --- smoothness of the 1D null data in nodes (default None for 0D
      data)
    - *valtype* --- ``'h0'`` (default), ``'p'`` or ``'z'`` as in :func:`val`
    - *niter* --- number of datasets (default 1000)
    - *alpha* --- Type I error rate (default 0.05)
    - *progress_bar* --- if True (default), show a progress bar

    :Returns:

    - **FPRValidator** with results (see :func:`val`)

    :Example:

        Eight observations of 1D data with 101 nodes and FWHM 20.

        >>> import spm1d
        >>> validator = spm1d.util._val.val_ttest( 8, Q=101, fwhm=20, niter=200, progress_bar=False )
        >>> print( type( validator ).__name__ )
        FPRValidator
    '''
    from ... stats import ttest
    rng = _get_rng(J, Q, fwhm)
    fn  = lambda y: ttest(y, 0)
    u   = _t_isf(alpha, J-1, Q, fwhm)
    return val(fn, rng, alpha=alpha, valtype=valtype, u=u, niter=niter, progress_bar=progress_bar, fwhm=fwhm)


@spm1d_timer
def val_ttest_paired(J, Q=None, fwhm=None, valtype='h0', niter=1000, alpha=0.05, progress_bar=True):
    '''
    False positive rate of ``spm1d.stats.ttest_paired`` on null data.

    :Parameters:

    - *J* --- number of subjects

    - *Q* --- number of continuum nodes (default None for 0D data)
    - *fwhm* --- smoothness of the 1D null data in nodes (default None for 0D
      data)
    - *valtype* --- ``'h0'`` (default), ``'p'`` or ``'z'`` as in :func:`val`
    - *niter* --- number of datasets (default 1000)
    - *alpha* --- Type I error rate (default 0.05)
    - *progress_bar* --- if True (default), show a progress bar

    :Returns:

    - **FPRValidator** with results (see :func:`val`)

    :Example:

        Eight subjects (0D data).

        >>> import spm1d
        >>> validator = spm1d.util._val.val_ttest_paired( 8, niter=200, progress_bar=False )
        >>> print( type( validator ).__name__ )
        FPRValidator
    '''
    def _ttest_paired(y, A):
        from ... stats import ttest_paired
        u  = np.unique(A)
        y0 = y[A==u[0]]
        y1 = y[A==u[1]]
        return ttest_paired(y0, y1)

    A   = np.array([0]*J + [1]*J)
    rng = _get_rng(2*J, Q, fwhm)
    fn  = lambda y: _ttest_paired(y, A)
    u   = _t_isf(alpha, J-1, Q, fwhm)
    return val(fn, rng, alpha=alpha, valtype=valtype, u=u, niter=niter, progress_bar=progress_bar, fwhm=fwhm)


@spm1d_timer
def val_ttest2(JJ, ss=(1,1), Q=None, fwhm=None, valtype='h0', niter=1000, alpha=0.05, progress_bar=True, cov_model='unstructured'):
    '''
    False positive rate of ``spm1d.stats.ttest2`` on null data.

    :Parameters:

    - *JJ* --- pair of group sizes
    - *ss* --- pair of error standard deviations (default (1, 1))

    - *Q* --- number of continuum nodes (default None for 0D data)
    - *fwhm* --- smoothness of the 1D null data in nodes (default None for 0D
      data)
    - *valtype* --- ``'h0'`` (default), ``'p'`` or ``'z'`` as in :func:`val`
    - *niter* --- number of datasets (default 1000)
    - *alpha* --- Type I error rate (default 0.05)
    - *progress_bar* --- if True (default), show a progress bar
    - *cov_model* --- covariance model passed to the procedure (default
      ``'unstructured'``). ``valtype='z'`` requires ``'iid'``

    :Returns:

    - **FPRValidator** with results (see :func:`val`)

    :Example:

        Groups of eight and twelve with unequal variance (0D data).

        >>> import spm1d
        >>> validator = spm1d.util._val.val_ttest2( (8, 12), (1, 2), niter=200, progress_bar=False )
        >>> print( type( validator ).__name__ )
        FPRValidator
    '''
    if valtype == 'z' and (cov_model != 'iid'):
        from ... exceptions import SPM1DError
        raise SPM1DError('"valtype" cannot be "z" unless cov_model="iid"')

    def _ttest2(y, A, cov_model='unstructured'):
        from ... stats import ttest2 as spm1d_stats_ttest2
        u  = np.unique(A)
        y0 = y[A==u[0]]
        y1 = y[A==u[1]]
        return spm1d_stats_ttest2(y0, y1, cov_model=cov_model)

    J0,J1 = JJ
    J     = sum(JJ)
    A     = np.array(  [0]*J0 + [1]*J1  )
    s     = np.hstack(  [[s]*j for s,j in zip(ss,JJ)]  )
    _rng  = _get_rng(J, Q, fwhm)
    rng   = lambda: (s * _rng().T).T
    fn    = lambda y: _ttest2(y, A, cov_model=cov_model)
    u     = _t_isf(alpha, J-2, Q, fwhm)
    return val(fn, rng, alpha=alpha, valtype=valtype, u=u, niter=niter, progress_bar=progress_bar, fwhm=fwhm)
