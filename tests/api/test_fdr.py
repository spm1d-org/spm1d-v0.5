'''
FDR inference agrees with the Benjamini-Hochberg procedure.
'''

import numpy as np
import pytest
from scipy import stats

import rft1d
import spm1d


def _reference(p, alpha):
    q   = p.size
    ind = np.argsort(p)
    ec  = (np.arange(q) + 1) / q
    pc  = np.minimum.accumulate((p[ind] / ec)[::-1])[::-1]
    out = np.empty(q)
    out[ind] = np.minimum(pc, 1)
    return out, out <= alpha


def _spm():
    np.random.seed(0)
    y  = rft1d.randn1d(12, 101, 20.0, pad=True)
    y[:, 35:65] -= 1.2
    return spm1d.stats.ttest(y)


def _rejected(ti):
    b = np.zeros(ti.z.size, dtype=bool)
    for c in ti.clusters:
        q0, q1 = c.endpoints
        b[int(np.ceil(q0)):int(np.floor(q1)) + 1] = True
    return b


@pytest.mark.parametrize('dirn', [0, 1, -1])
def test_fdr_matches_benjamini_hochberg(dirn):
    spm  = _spm()
    ti   = spm.inference(0.05, method='fdr', dirn=dirn)
    z, v = spm.z, spm.df[1]
    if dirn == 0:
        p = 2 * stats.t.sf(np.abs(z), v)
    elif dirn == 1:
        p = stats.t.sf(z, v)
    else:
        p = stats.t.cdf(z, v)
    pc, rej = _reference(p, 0.05)
    assert np.allclose(np.asarray(ti._iresults.p_point), pc)
    assert np.array_equal(_rejected(ti), rej)


def test_fdr_two_tailed_p_values_are_two_tailed():
    spm  = _spm()
    p2   = np.asarray(spm.inference(0.05, method='fdr', dirn=0)._iresults.p_point)
    p1   = np.asarray(spm.inference(0.05, method='fdr', dirn=-1)._iresults.p_point)
    i    = spm.z < 0
    assert np.all(p2[i] >= p1[i] - 1e-12)
