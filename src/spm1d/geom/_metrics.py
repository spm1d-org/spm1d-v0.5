'''
Cluster size metrics.
'''

# Copyright (C) 2026  Todd Pataky

import numpy as np


def trapz(y):
    '''
    Trapezoidal integral of a 1D array with unit spacing.

    :Parameters:

    - *y* --- (n,) array

    :Returns:

    - Integral as a float

    :Example:

        >>> import spm1d
        >>> print( spm1d.geom.trapz( [0, 1, 0] ) )
        1.0
    '''
    y = np.asarray( y, dtype=float ).ravel()
    if y.size < 2:
        return float( y.sum() )
    return float( 0.5 * (y[1:] + y[:-1]).sum() )
