"""
Field-level threshold for the K2 normality statistic using EC densities
tabulated by simulation (see scripts/k2_ec/gen_k2_ec_table.py).
"""

# Copyright (C) 2026  Todd Pataky

import os
import numpy as np

_TABLE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                      'k2_ec_table.npz')
_CACHE = {}


def _table():
    if 'd' not in _CACHE:
        if not os.path.exists(_TABLE):
            from ... exceptions import SPM1DError
            raise SPM1DError(
                'The K2 field threshold needs its calibration table and '
                f'"{os.path.basename(_TABLE)}" is not installed. Regenerate '
                'it with scripts/k2_ec/gen_k2_ec_table.py.' )
        d = np.load(_TABLE)
        if 'rho0' not in d.files:
            from ... exceptions import SPM1DError
            raise SPM1DError(
                f'"{os.path.basename(_TABLE)}" predates the R0 term and has '
                'no "rho0". Regenerate it with scripts/k2_ec/gen_k2_ec_table.py.' )
        _CACHE['d'] = dict(J=d['J'].astype(float), u=d['u'], h=d['h'],
                           rho0=d['rho0'], nfields=d['nfields'],
                           nsamples0=d['nsamples0'])
    return _CACHE['d']


def _plane(name, J, u):
    """
    One tabulated density at (J, u) interpolated linearly in u and 1/J.
    """
    d  = _table()
    JJ, uu, pp = d['J'], d['u'], d[name]
    u  = np.asarray(u, dtype=float)
    J  = float(J)
    Jc = min(J, JJ[-1])
    i  = int(np.searchsorted(JJ, Jc, side='right') - 1)
    if (i >= JJ.size - 1) or (JJ[i] == Jc):
        p = pp[min(i, JJ.size - 1)]
    else:                                   # linear in 1/J
        x0, x1 = 1.0/JJ[i], 1.0/JJ[i+1]
        w      = (1.0/Jc - x0) / (x1 - x0)
        p      = (1 - w) * pp[i] + w * pp[i+1]
    return np.interp(u, uu, p, left=p[0], right=0.0)


def ec_density(J, u):
    """Expected number of K2 upcrossings per resel."""
    return _plane('h', J, u)


def point_sf(J, u):
    """
    Probability that K2 exceeds u at a single node.
    """
    return _plane('rho0', J, u)


def _resels(resels):
    r = np.ravel(np.asarray(resels, dtype=float))
    if r.size != 2:
        from ... exceptions import SPM1DError
        raise SPM1DError('The K2 field threshold needs (R0, R1) resel counts. '
                         f'got {r.size} value(s).')
    return float(r[0]), float(r[1])


def _ec(u, J, resels):
    """Expected Euler characteristic."""
    R0, R1 = _resels(resels)
    return R0 * np.asarray(point_sf(J, u), dtype=float) \
         + R1 * np.asarray(ec_density(J, u), dtype=float)


def sf(u, J, resels):
    """Probability that the field maximum exceeds u."""
    return float( min(1.0, float(_ec(u, J, resels))) )


def isf(alpha, J, resels):
    """Critical height."""
    uu     = _table()['u']
    ec     = _ec(uu, J, resels)
    if ec[0] <= alpha:                      # even the lowest level is rare
        return float(uu[0])
    below  = np.nonzero(ec <= alpha)[0]
    if below.size == 0:
        return float(uu[-1])                # off the top of the table
    i      = int(below[0])
    #  linear in u between the bracketing levels
    e0, e1 = ec[i-1], ec[i]
    if e0 == e1:
        return float(uu[i])
    w      = (e0 - alpha) / (e0 - e1)
    return float(uu[i-1] + w * (uu[i] - uu[i-1]))


def rft_k2(z, df, J, fwhm, resels, alpha=0.05, **kwargs):
    """
    Height-level inference for a K2 field.
    """
    from ... prob._results import InferenceResults1D
    from ... geom import assemble_clusters
    zc       = isf(alpha, J, resels)
    clusters = assemble_clusters(z, zc, dirn=1, circular=False)
    for i, c in enumerate(clusters):
        #  "c.max" is the cluster's peak. "c.height" on a pre-inference cluster
        #  is the threshold it was cut at.
        p           = sf(abs(c.max), J, resels)
        clusters[i] = c._as_inference_cluster(c.extent / fwhm, p,
                                             metric_type='height')
    #  Point-level p values are computed on request by SPMi1D.p_point.
    p_zmax  = sf(float(np.ma.max(z)), J, resels)
    return InferenceResults1D('rft', 'X2', z, alpha, df, 1, zc, None,
                              clusters, None, isparametric=True, p_zmax=p_zmax)
