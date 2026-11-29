'''
Two-tailed point-level permutation p values.
'''

import itertools
import numpy as np
import rft1d
import spm1d


def _exhaustive_max_abs(y):
    n   = y.shape[0]
    out = []
    for signs in itertools.product([1, -1], repeat=n):
        s  = np.array(signs)[:, None] * y
        t  = s.mean(0) / (s.std(0, ddof=1) / np.sqrt(n))
        out.append(np.abs(t).max())
    return np.array(out)


def test_two_tailed_point_p_matches_exhaustive_null():
    np.random.seed(0)
    y   = rft1d.randn1d(8, 101, 20.0, pad=True)
    y[:, 40:60] += 1.5
    spm = spm1d.stats.ttest(y)
    ti  = spm.inference(0.05, method='perm', dirn=0, nperm=-1)   # all 256 sign flips
    Z   = _exhaustive_max_abs(y)
    ref = np.array([(Z > abs(z)).mean() for z in spm.z])
    p   = np.asarray(ti._iresults.p_point)
    i   = ref > 1 / Z.size
    assert np.allclose(p[i & (ref <= 0.05)], ref[i & (ref <= 0.05)])
    assert np.isclose(ti.p_zmax, max((Z > ti.zmax).mean(), 1 / Z.size))
