
'''
Shapiro-Wilk normality test.
'''

# Copyright (C) 2026  Todd Pataky


import numpy as np


__all__ = ['residuals']


def sw_single_node(x):
    from scipy.stats import shapiro
    w, p = shapiro(x)
    return float(w), float(p)


def residuals(y):
    '''
    Shapiro-Wilk normality test for model residuals. 1D p values are
    uncorrected for multiple comparisons.

    :Parameters:

    - *y* --- residuals as a (J,) or (J,Q) array

    :Returns:

    - *w* --- W statistic (a (Q,) array for 1D data)
    - *p* --- p value (a (Q,) array for 1D data)

    :Example:

        >>> spm  = spm1d.stats.anova1( y, A )
        >>> w, p = residuals( spm.residuals )
    '''
    y = np.asarray(y, dtype=float)
    if y.ndim == 1:
        return sw_single_node(y)
    w, p = np.array( [sw_single_node(yy)  for yy in y.T] ).T
    return w, p
