'''
Uniform interface to the spm1d.stats procedures.

All procedures in this module are called in the same way::

    spm1d.stats.c.TESTNAME(y, x, **kwargs)

``y`` is the dependent variable and ``x`` holds the independent variables as a
``(J,)`` or ``(J,nfactors)`` array. Two-sample and paired procedures split
``y`` into two groups using sorted labels in ``x``.
'''

# Copyright (C) 2026  Todd Pataky

import numpy as _np


#  ------------------------------------------------------------- pass-through
#  These already take (y, x). The wrappers only give them uniform docstrings.

def ttest(y, x=0, **kwargs):
    '''
    One-sample t test.

    :Parameters:

    - *y* --- dependent variable as a ``(J,)`` array for 0D data or a ``(J,Q)``
      array for 1D data
    - *x* --- datum as a scalar for 0D data or a scalar or ``(Q,)`` array for
      1D data (default 0)

    :Returns:

    - **SPM0D** or **SPM1D** object as returned by
      :func:`spm1d.stats.ttest`

    :Example:

        >>> import spm1d
        >>> y,   = spm1d.rng.ttest( nsubj=8, Q=101, fwhm=20, seed=0 )
        >>> spmi = spm1d.stats.c.ttest( y, 0 ).inference( 0.05 )

    See :func:`spm1d.stats.ttest`
    '''
    from .. import ttest as f
    return f(y, x, **kwargs)

def regress(y, x, **kwargs):
    '''
    Linear regression.

    :Parameters:

    - *y* --- dependent variable as a ``(J,)`` array for 0D data or a ``(J,Q)``
      array for 1D data
    - *x* --- independent variable as a ``(J,)`` array

    :Returns:

    - **SPM0D** or **SPM1D** object as returned by
      :func:`spm1d.stats.regress`

    :Example:

        >>> import spm1d
        >>> y, x = spm1d.rng.regress( J=12, Q=101, fwhm=20, seed=0 )
        >>> spmi = spm1d.stats.c.regress( y, x ).inference( 0.05 )

    See :func:`spm1d.stats.regress`
    '''
    from .. import regress as f
    return f(y, x, **kwargs)

def anova1(y, x, **kwargs):
    '''
    One-way ANOVA.

    :Parameters:

    - *y* --- dependent variable as a ``(J,)`` array for 0D data or a ``(J,Q)``
      array for 1D data
    - *x* --- group labels as a ``(J,)`` array with one integer label per group

    :Returns:

    - **SPM0D** or **SPM1D** object as returned by
      :func:`spm1d.stats.anova1`

    :Example:

        >>> import spm1d
        >>> y, x = spm1d.rng.anova1( nlevels=3, nsubj=8, Q=101, fwhm=20, seed=0 )
        >>> spmi = spm1d.stats.c.anova1( y, x ).inference( 0.05 )

    See :func:`spm1d.stats.anova1`
    '''
    from .. import anova1 as f
    return f(y, x, **kwargs)

def hotellings(y, x=None, **kwargs):
    '''
    One-sample Hotelling's T2 test.

    :Parameters:

    - *y* --- dependent variable as a ``(J,I)`` array for 0D data or a
      ``(J,Q,I)`` array for 1D data
    - *x* --- datum as a scalar or ``(I,)`` array for 0D data or a scalar or
      ``(Q,I)`` array for 1D data (default zero)

    :Returns:

    - **SPM0D** or **SPM1D** object as returned by
      :func:`spm1d.stats.hotellings`

    :Example:

        >>> import spm1d
        >>> y,   = spm1d.rng.hotellings( nsubj=8, Q=101, fwhm=20, seed=0 )
        >>> spmi = spm1d.stats.c.hotellings( y ).inference( 0.05 )

    See :func:`spm1d.stats.hotellings`
    '''
    from .. import hotellings as f
    return f(y, x, **kwargs)

def cca(y, x, **kwargs):
    '''
    Canonical correlation analysis.

    :Parameters:

    - *y* --- dependent variable as a ``(J,I)`` array for 0D data or a
      ``(J,Q,I)`` array for 1D data
    - *x* --- independent variable as a ``(J,)`` array

    :Returns:

    - **SPM0D** or **SPM1D** object as returned by
      :func:`spm1d.stats.cca`

    :Example:

        >>> import spm1d
        >>> y, x = spm1d.rng.cca( J=12, Q=101, fwhm=20, seed=0 )
        >>> spmi = spm1d.stats.c.cca( y, x ).inference( 0.05 )

    See :func:`spm1d.stats.cca`
    '''
    from .. import cca as f
    return f(y, x, **kwargs)

def manova1(y, x, **kwargs):
    '''
    One-way MANOVA.

    :Parameters:

    - *y* --- dependent variable as a ``(J,I)`` array for 0D data or a
      ``(J,Q,I)`` array for 1D data
    - *x* --- group labels as a ``(J,)`` array with one integer label per group

    :Returns:

    - **SPM0D** or **SPM1D** object as returned by
      :func:`spm1d.stats.manova1`

    :Example:

        >>> import spm1d
        >>> y, x = spm1d.rng.manova1( nlevels=3, nsubj=8, Q=101, fwhm=20, seed=0 )
        >>> spmi = spm1d.stats.c.manova1( y, x ).inference( 0.05 )

    See :func:`spm1d.stats.manova1`
    '''
    from .. import manova1 as f
    return f(y, x, **kwargs)


#  ---------------------------------------------------------------- factorial
#  one column of "x" per factor in the procedure's own argument order

def anova1rm(y, x, **kwargs):
    '''
    One-way repeated-measures ANOVA.

    :Parameters:

    - *y* --- dependent variable as a ``(J,)`` array for 0D data or a ``(J,Q)``
      array for 1D data
    - *x* --- condition and subject labels as a ``(J,2)`` array (columns
      condition and subject)

    :Returns:

    - **SPM0D** or **SPM1D** object as returned by
      :func:`spm1d.stats.anova1rm`

    :Example:

        >>> import numpy as np
        >>> import spm1d
        >>> y, A, SUBJ = spm1d.rng.anova1rm( nlevels=3, nsubj=8, Q=101, fwhm=20, seed=0 )
        >>> x    = np.column_stack( [A, SUBJ] )
        >>> spmi = spm1d.stats.c.anova1rm( y, x ).inference( 0.05 )

    See :func:`spm1d.stats.anova1rm`
    '''
    from .. import anova1rm as f
    return f(y, *x.T, **kwargs)


def anova2(y, x, **kwargs):
    '''
    Two-way ANOVA.

    :Parameters:

    - *y* --- dependent variable as a ``(J,)`` array for 0D data or a ``(J,Q)``
      array for 1D data
    - *x* --- factor labels as a ``(J,2)`` array (columns A and B)

    :Returns:

    - **SPMList** as returned by
      :func:`spm1d.stats.anova2`

    :Example:

        >>> import numpy as np
        >>> import spm1d
        >>> y, A, B = spm1d.rng.anova2( nlevels=(2, 3), nsubj=5, Q=101, fwhm=20, seed=0 )
        >>> x    = np.column_stack( [A, B] )
        >>> spmi = spm1d.stats.c.anova2( y, x ).inference( 0.05 )

    See :func:`spm1d.stats.anova2`
    '''
    from .. import anova2 as f
    return f(y, *x.T, **kwargs)


def anova2nested(y, x, **kwargs):
    '''
    Two-way nested ANOVA.

    :Parameters:

    - *y* --- dependent variable as a ``(J,)`` array for 0D data or a ``(J,Q)``
      array for 1D data
    - *x* --- factor labels as a ``(J,2)`` array (columns A and B nested in A)

    :Returns:

    - **SPMList** as returned by
      :func:`spm1d.stats.anova2nested`

    :Example:

        >>> import numpy as np
        >>> import spm1d
        >>> y, A, B = spm1d.rng.anova2( nlevels=(2, 3), nsubj=5, Q=101, fwhm=20, seed=0 )
        >>> x    = np.column_stack( [A, B] )
        >>> spmi = spm1d.stats.c.anova2nested( y, x ).inference( 0.05 )

    See :func:`spm1d.stats.anova2nested`
    '''
    from .. import anova2nested as f
    return f(y, *x.T, **kwargs)


def anova2onerm(y, x, **kwargs):
    '''
    Two-way mixed ANOVA with factor A between subjects and factor B within
    subjects.

    :Parameters:

    - *y* --- dependent variable as a ``(J,)`` array for 0D data or a ``(J,Q)``
      array for 1D data
    - *x* --- factor and subject labels as a ``(J,3)`` array (columns A, B and
      subject)

    :Returns:

    - **SPMList** as returned by
      :func:`spm1d.stats.anova2onerm`

    :Example:

        >>> import numpy as np
        >>> import spm1d
        >>> y, A, B, SUBJ = spm1d.rng.anova2onerm( nlevels=(2, 3), nsubj=8, Q=101, fwhm=20, seed=0 )
        >>> x    = np.column_stack( [A, B, SUBJ] )
        >>> spmi = spm1d.stats.c.anova2onerm( y, x ).inference( 0.05 )

    See :func:`spm1d.stats.anova2onerm`
    '''
    from .. import anova2onerm as f
    return f(y, *x.T, **kwargs)


def anova2rm(y, x, **kwargs):
    '''
    Two-way repeated-measures ANOVA.

    :Parameters:

    - *y* --- dependent variable as a ``(J,)`` array for 0D data or a ``(J,Q)``
      array for 1D data
    - *x* --- factor and subject labels as a ``(J,3)`` array (columns A, B and
      subject)

    :Returns:

    - **SPMList** as returned by
      :func:`spm1d.stats.anova2rm`

    :Example:

        >>> import numpy as np
        >>> import spm1d
        >>> y, A, B, SUBJ = spm1d.rng.anova2rm( nlevels=(2, 3), nsubj=8, Q=101, fwhm=20, seed=0 )
        >>> x    = np.column_stack( [A, B, SUBJ] )
        >>> spmi = spm1d.stats.c.anova2rm( y, x ).inference( 0.05 )

    See :func:`spm1d.stats.anova2rm`
    '''
    from .. import anova2rm as f
    return f(y, *x.T, **kwargs)


def anova3(y, x, **kwargs):
    '''
    Three-way ANOVA.

    :Parameters:

    - *y* --- dependent variable as a ``(J,)`` array for 0D data or a ``(J,Q)``
      array for 1D data
    - *x* --- factor labels as a ``(J,3)`` array (columns A, B and C)

    :Returns:

    - **SPMList** as returned by
      :func:`spm1d.stats.anova3`

    :Example:

        >>> import numpy as np
        >>> import spm1d
        >>> y, A, B, C = spm1d.rng.anova3( nlevels=(2, 2, 2), nsubj=5, Q=101, fwhm=20, seed=0 )
        >>> x    = np.column_stack( [A, B, C] )
        >>> spmi = spm1d.stats.c.anova3( y, x ).inference( 0.05 )

    See :func:`spm1d.stats.anova3`
    '''
    from .. import anova3 as f
    return f(y, *x.T, **kwargs)


def anova3nested(y, x, **kwargs):
    '''
    Three-way nested ANOVA.

    :Parameters:

    - *y* --- dependent variable as a ``(J,)`` array for 0D data or a ``(J,Q)``
      array for 1D data
    - *x* --- factor labels as a ``(J,3)`` array (columns A, B nested in A and
      C nested in B)

    :Returns:

    - **SPMList** as returned by
      :func:`spm1d.stats.anova3nested`

    :Example:

        >>> import numpy as np
        >>> import spm1d
        >>> y, A, B, C = spm1d.rng.anova3( nlevels=(2, 2, 2), nsubj=5, Q=101, fwhm=20, seed=0 )
        >>> x    = np.column_stack( [A, B, C] )
        >>> spmi = spm1d.stats.c.anova3nested( y, x ).inference( 0.05 )

    See :func:`spm1d.stats.anova3nested`
    '''
    from .. import anova3nested as f
    return f(y, *x.T, **kwargs)


def anova3onerm(y, x, **kwargs):
    '''
    Three-way mixed ANOVA with factors A and B between subjects and factor C
    within subjects.

    :Parameters:

    - *y* --- dependent variable as a ``(J,)`` array for 0D data or a ``(J,Q)``
      array for 1D data
    - *x* --- factor and subject labels as a ``(J,4)`` array (columns A, B, C
      and subject)

    :Returns:

    - **SPMList** as returned by
      :func:`spm1d.stats.anova3onerm`

    :Example:

        >>> import numpy as np
        >>> import spm1d
        >>> y, A, B, C, SUBJ = spm1d.rng.anova3onerm( nlevels=(2, 2, 2), nsubj=8, Q=101, fwhm=20, seed=0 )
        >>> x    = np.column_stack( [A, B, C, SUBJ] )
        >>> spmi = spm1d.stats.c.anova3onerm( y, x ).inference( 0.05 )

    See :func:`spm1d.stats.anova3onerm`
    '''
    from .. import anova3onerm as f
    return f(y, *x.T, **kwargs)


def anova3rm(y, x, **kwargs):
    '''
    Three-way repeated-measures ANOVA.

    :Parameters:

    - *y* --- dependent variable as a ``(J,)`` array for 0D data or a ``(J,Q)``
      array for 1D data
    - *x* --- factor and subject labels as a ``(J,4)`` array (columns A, B, C
      and subject)

    :Returns:

    - **SPMList** as returned by
      :func:`spm1d.stats.anova3rm`

    :Example:

        >>> import numpy as np
        >>> import spm1d
        >>> y, A, B, C, SUBJ = spm1d.rng.anova3rm( nlevels=(2, 2, 2), nsubj=8, Q=101, fwhm=20, seed=0 )
        >>> x    = np.column_stack( [A, B, C, SUBJ] )
        >>> spmi = spm1d.stats.c.anova3rm( y, x ).inference( 0.05 )

    See :func:`spm1d.stats.anova3rm`
    '''
    from .. import anova3rm as f
    return f(y, *x.T, **kwargs)


def anova3tworm(y, x, **kwargs):
    '''
    Three-way mixed ANOVA with factor A between subjects and factors B and C
    within subjects.

    :Parameters:

    - *y* --- dependent variable as a ``(J,)`` array for 0D data or a ``(J,Q)``
      array for 1D data
    - *x* --- factor and subject labels as a ``(J,4)`` array (columns A, B, C
      and subject)

    :Returns:

    - **SPMList** as returned by
      :func:`spm1d.stats.anova3tworm`

    :Example:

        >>> import numpy as np
        >>> import spm1d
        >>> y, A, B, C, SUBJ = spm1d.rng.anova3tworm( nlevels=(2, 2, 2), nsubj=8, Q=101, fwhm=20, seed=0 )
        >>> x    = np.column_stack( [A, B, C, SUBJ] )
        >>> spmi = spm1d.stats.c.anova3tworm( y, x ).inference( 0.05 )

    See :func:`spm1d.stats.anova3tworm`
    '''
    from .. import anova3tworm as f
    return f(y, *x.T, **kwargs)


def manova2(y, x, **kwargs):
    '''
    Two-way MANOVA.

    :Parameters:

    - *y* --- dependent variable as a ``(J,I)`` array for 0D data or a
      ``(J,Q,I)`` array for 1D data
    - *x* --- factor labels as a ``(J,2)`` array (columns A and B)

    :Returns:

    - **SPMList** as returned by
      :func:`spm1d.stats.manova2`

    :Example:

        >>> import numpy as np
        >>> import spm1d
        >>> y, A, B = spm1d.rng.manova2( nlevels=(2, 3), nsubj=5, Q=101, fwhm=20, seed=0 )
        >>> x    = np.column_stack( [A, B] )
        >>> spmi = spm1d.stats.c.manova2( y, x ).inference( 0.05 )

    See :func:`spm1d.stats.manova2`
    '''
    from .. import manova2 as f
    return f(y, *x.T, **kwargs)


def manova3(y, x, **kwargs):
    '''
    Three-way MANOVA.

    :Parameters:

    - *y* --- dependent variable as a ``(J,I)`` array for 0D data or a
      ``(J,Q,I)`` array for 1D data
    - *x* --- factor labels as a ``(J,3)`` array (columns A, B and C)

    :Returns:

    - **SPMList** as returned by
      :func:`spm1d.stats.manova3`

    :Example:

        >>> import numpy as np
        >>> import spm1d
        >>> y, A, B, C = spm1d.rng.manova3( nlevels=(2, 2, 2), nsubj=5, Q=101, fwhm=20, seed=0 )
        >>> x    = np.column_stack( [A, B, C] )
        >>> spmi = spm1d.stats.c.manova3( y, x ).inference( 0.05 )

    See :func:`spm1d.stats.manova3`
    '''
    from .. import manova3 as f
    return f(y, *x.T, **kwargs)


def mancova(y, x, **kwargs):
    '''
    One-way MANCOVA.

    :Parameters:

    - *y* --- dependent variable as a ``(J,I)`` array for 0D data or a
      ``(J,Q,I)`` array for 1D data
    - *x* --- group labels and covariates as a ``(J,1+k)`` array (columns group
      and k covariates)

    :Returns:

    - **SPM0D** or **SPM1D** object as returned by
      :func:`spm1d.stats.mancova`

    :Example:

        >>> import numpy as np
        >>> import spm1d
        >>> y, A, cov = spm1d.rng.mancova( nlevels=3, nsubj=8, Q=101, fwhm=20, seed=0 )
        >>> x    = np.column_stack( [A, cov] )
        >>> spmi = spm1d.stats.c.mancova( y, x ).inference( 0.05 )

    See :func:`spm1d.stats.mancova`
    '''
    #  one factor column followed by the covariate column(s)
    from .. import mancova as f
    x = _np.asarray( x )
    return f(y, x[:, 0], x[:, 1:] if (x.shape[1] > 2) else x[:, 1], **kwargs)


def ancova(y, x, **kwargs):
    '''
    One-way ANCOVA.

    :Parameters:

    - *y* --- dependent variable as a ``(J,)`` array for 0D data or a ``(J,Q)``
      array for 1D data
    - *x* --- group labels and covariates as a ``(J,1+k)`` array (columns group
      and k covariates)

    :Returns:

    - **SPM0D** or **SPM1D** object as returned by
      :func:`spm1d.stats.ancova`

    :Example:

        >>> import numpy as np
        >>> import spm1d
        >>> y, A, cov = spm1d.rng.ancova( nlevels=3, nsubj=8, Q=101, fwhm=20, seed=0 )
        >>> x    = np.column_stack( [A, cov] )
        >>> spmi = spm1d.stats.c.ancova( y, x ).inference( 0.05 )

    See :func:`spm1d.stats.ancova`
    '''
    #  one factor column followed by the covariate column(s)
    from .. import ancova as f
    x = _np.asarray( x )
    return f(y, x[:, 0], x[:, 1:] if (x.shape[1] > 2) else x[:, 1], **kwargs)


#  ------------------------------------------------------------- group-split
#  "x" holds two labels. The procedure wants the two groups separately.

def _split(y, x):
    ux = _np.unique(x)
    if ux.size != 2:
        from ... exceptions import SPM1DError
        raise SPM1DError(
            f'This procedure needs exactly two groups; "x" holds {ux.size}.' )
    return y[x == ux[0]], y[x == ux[1]]

def hotellings2(y, x, **kwargs):
    '''
    Two-sample Hotelling's T2 test.

    :Parameters:

    - *y* --- dependent variable as a ``(J,I)`` array for 0D data or a
      ``(J,Q,I)`` array for 1D data
    - *x* --- group labels as a ``(J,)`` array with two integer group
      indicators (e.g., 0 and 1)

    :Returns:

    - **SPM0D** or **SPM1D** object as returned by
      :func:`spm1d.stats.hotellings2`

    :Example:

        >>> import spm1d
        >>> y, x = spm1d.rng.manova1( nlevels=2, nsubj=8, Q=101, fwhm=20, seed=0 )
        >>> spmi = spm1d.stats.c.hotellings2( y, x ).inference( 0.05 )

    See :func:`spm1d.stats.hotellings2`
    '''
    from .. import hotellings2 as f
    y0, y1 = _split(y, x)
    return f(y0, y1, **kwargs)

def hotellings_paired(y, x, **kwargs):
    '''
    Paired Hotelling's T2 test.

    :Parameters:

    - *y* --- dependent variable as a ``(J,I)`` array for 0D data or a
      ``(J,Q,I)`` array for 1D data
    - *x* --- condition labels as a ``(J,)`` array with two integer condition
      indicators (e.g., 0 and 1). Both conditions must have the same subject
      order

    :Returns:

    - **SPM0D** or **SPM1D** object as returned by
      :func:`spm1d.stats.hotellings_paired`

    :Example:

        >>> import spm1d
        >>> g    = spm1d.rng.ANOVA( (2,), rm='A', nsubj=8, Q=101, fwhm=20, ncomp=3, seed=0 )
        >>> y, x, SUBJ = g.random().astuple()
        >>> spmi = spm1d.stats.c.hotellings_paired( y, x ).inference( 0.05 )

    See :func:`spm1d.stats.hotellings_paired`
    '''
    from .. import hotellings_paired as f
    y0, y1 = _split(y, x)
    return f(y0, y1, **kwargs)

def ttest2(y, x, **kwargs):
    '''
    Two-sample t test.

    :Parameters:

    - *y* --- dependent variable as a ``(J,)`` array for 0D data or a ``(J,Q)``
      array for 1D data
    - *x* --- group labels as a ``(J,)`` array with two integer group
      indicators (e.g., 0 and 1)

    :Returns:

    - **SPM0D** or **SPM1D** object as returned by
      :func:`spm1d.stats.ttest2`

    :Example:

        >>> import spm1d
        >>> y, x = spm1d.rng.anova1( nlevels=2, nsubj=8, Q=101, fwhm=20, seed=0 )
        >>> spmi = spm1d.stats.c.ttest2( y, x ).inference( 0.05 )

    See :func:`spm1d.stats.ttest2`
    '''
    from .. import ttest2 as f
    y0, y1 = _split(y, x)
    return f(y0, y1, **kwargs)

def ttest_paired(y, x, **kwargs):
    '''
    Paired t test.

    :Parameters:

    - *y* --- dependent variable as a ``(J,)`` array for 0D data or a ``(J,Q)``
      array for 1D data
    - *x* --- condition labels as a ``(J,)`` array with two integer condition
      indicators (e.g., 0 and 1). Both conditions must have the same subject
      order

    :Returns:

    - **SPM0D** or **SPM1D** object as returned by
      :func:`spm1d.stats.ttest_paired`

    :Example:

        >>> import spm1d
        >>> y, x, SUBJ = spm1d.rng.anova1rm( nlevels=2, nsubj=8, Q=101, fwhm=20, seed=0 )
        >>> spmi = spm1d.stats.c.ttest_paired( y, x ).inference( 0.05 )

    See :func:`spm1d.stats.ttest_paired`
    '''
    #  "ttest_paired" is called directly rather than "ttest(y0 - y1, 0)" so
    #  that the paired procedure itself is exercised.
    from .. import ttest_paired as f
    y0, y1 = _split(y, x)
    return f(y0, y1, **kwargs)


#  ------------------------------------------------------------------ the odd one

def normality(y, x=None, **kwargs):
    '''
    D'Agostino-Pearson K2 normality test of residuals.

    :Parameters:

    - *y* --- residuals as a ``(J,)`` array for 0D data or a ``(J,Q)`` array
      for 1D data
    - *x* --- ignored

    :Returns:

    - **SPM0D** or **SPM1D** object

    :Example:

        >>> import spm1d
        >>> y,   = spm1d.rng.ttest( nsubj=8, Q=101, fwhm=20, seed=0 )
        >>> t    = spm1d.stats.ttest( y, 0 )
        >>> spmi = spm1d.stats.c.normality( t.residuals ).inference( 0.05 )

    See the ``test_normality`` method in :doc:`/api/classes`.
    '''
    from .. _diag.normality import normality_residuals
    return normality_residuals(y, **kwargs)
