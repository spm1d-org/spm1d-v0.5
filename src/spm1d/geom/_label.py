
# Copyright (C) 2026  Todd Pataky

import numpy as np


def bwlabel(b, merge_wrapped=False):
    '''
    Label clusters of a 1D binary field.

    Equivalent to
    :func:`scipy.ndimage.label` (float labels).

    :Parameters:

    - *b* --- (Q,) boolean array
    - *merge_wrapped* --- if True, merge clusters touching both domain ends
      (default False)

    :Returns:

    - *L* --- (Q,) float array: 0 outside clusters and labels 1, 2, ... inside
    - *n* --- number of clusters

    :Example:

        >>> import numpy as np
        >>> import spm1d
        >>> b    = np.array( [1, 1, 0, 0, 1, 0, 1, 1], dtype=bool )
        >>> L, n = spm1d.geom.bwlabel( b )
        >>> L
        array([1., 1., 0., 0., 2., 0., 3., 3.])
        >>> n
        3
        >>> L, n = spm1d.geom.bwlabel( b, merge_wrapped=True )
        >>> L
        array([1., 1., 0., 0., 2., 0., 1., 1.])
        >>> n
        2
    '''
    Q      = b.size
    d      = np.diff(b+0)
    i0     = list(1 + np.argwhere(d==1).flatten())
    i1     = list(np.argwhere(d==-1).flatten())
    if b[0]:
        i0 = [0] + i0
    if b[-1]:
        i1.append(Q-1)
    n      = len(i0)
    L      = np.zeros(Q)
    for i,(ii0,ii1) in enumerate(zip(i0,i1)):
        L[ii0:ii1+1] = i+1
    if merge_wrapped and L[0] and L[-1]:
        L[L==L[-1]] = 1
        n -= 1
    return L,n