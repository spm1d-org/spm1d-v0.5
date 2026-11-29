# Copyright (C) 2026  Todd Pataky

import numpy as np


def build_permuter(cls, args, dim, roi=None, QQ=None):
    """
    Construct a permuter.
    """
    kw = {}
    if (dim == 1):
        kw['roi'] = roi
    if QQ is not None:
        kw['QQ']  = QQ
    return cls( *args, **kw )


def perm(stat, z, alpha=0.05, testname=None, args=None, nperm=None, dim=0, roi=None, effect=None, QQ=None, **kwargs):
    """
    Permutation inference. ``effect`` is the index of one contrast of a
    multi-contrast design if present, otherwise None. ``QQ`` is the variance
    model for studentized statistics (None for an iid fit).
    """
    if effect is not None:
        from . permuters import get_permuter
        cls      = get_permuter( testname, dim )
        #  Only the 1D permuters take a search region.
        permuter = build_permuter( cls, args, dim, roi, QQ )
        zz       = permuter.get_test_stat_original()
        if dim == 1:
            #  np.asarray would drop the mask of a search region.
            zz   = ( np.ma.stack(zz)
                     if any( np.ma.isMaskedArray(x)  for x in zz )
                     else np.asarray(zz) )
        #  np.asarray would drop the mask. Masked nodes become NaN and compare
        #  equal under equal_nan.
        _f = lambda x: np.ma.filled( np.ma.asarray(x, dtype=float), np.nan )
        if not np.allclose( _f(zz[effect]), _f(z), equal_nan=True ):
            from ... exceptions import SPM1DInternalError
            raise SPM1DInternalError(
                f'Recomputing effect {effect} of "{testname}" in the permuter gives '
                f'a different test statistic from the one being tested.' )
        results = perm(stat, zz, alpha=alpha, testname=testname, args=args,
                       nperm=nperm, dim=dim, roi=roi, QQ=QQ, **kwargs)
        return results[effect]

    from . nprandstate import NumpyRandomState
    _nprandstate = NumpyRandomState()

    #  F, T2 and X2 are one-tailed, so their direction is 1 as RFT records it.
    if stat != 'T':
        kwargs['dirn'] = 1


    if dim==0:
        if isinstance(z, (int,float)):
            from . perm0d import inference0d
            results = inference0d(stat, z, alpha=alpha, testname=testname, args=args, nperm=nperm, QQ=QQ, **kwargs)
        else:
            from . perm0d import inference0d_multi
            results = inference0d_multi(stat, z, alpha=alpha, testname=testname, args=args, nperm=nperm, QQ=QQ, **kwargs)

    elif dim==1:
        if z.ndim==1:
            from . perm1d import inference1d
            results = inference1d(stat, z, alpha=alpha, testname=testname, args=args, nperm=nperm, roi=roi, QQ=QQ, **kwargs)
        else:
            from . perm1d import inference1d_multi
            results = inference1d_multi(stat, z, alpha=alpha, testname=testname, args=args, nperm=nperm, roi=roi, QQ=QQ, **kwargs)

    for r in (results if isinstance(results, list) else [results]):
        r.extras.update( _nprandstate=_nprandstate )

    return results


