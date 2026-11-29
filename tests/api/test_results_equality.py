'''
Inference results compare on every attribute, not only the first one.
'''

import copy
import numpy as np
import pytest
import rft1d
import spm1d


@pytest.fixture(scope='module')
def spm():
    np.random.seed(0)
    return spm1d.stats.ttest( rft1d.randn1d(10, 101, 20.0, pad=True) )


@pytest.mark.parametrize('method', ['rft', 'perm', 'fdr', 'bonf', 'uncorr'])
def test_every_attribute_is_compared(spm, method):
    kw  = dict(nperm=100) if (method == 'perm') else {}
    ti  = spm.inference(0.05, method=method, roi=np.arange(101) < 60, **kw)
    assert ti == copy.deepcopy(ti)
    for attr, value in [('alpha', 0.01), ('zc', 99.0), ('p_set', 0.5)]:
        other = copy.deepcopy(ti._iresults)
        setattr(other, attr, value)
        assert ti._iresults != other, attr
    other = copy.deepcopy(ti._iresults)
    if other.p_point is None:
        other._p_zmax = 0.5
    else:
        other.p_point = other.p_point * 0.5
    assert ti._iresults != other
    assert ti._iresults.p_zmax != other.p_zmax


def test_none_and_masked_arrays(spm):
    from spm1d.util._eq import _equal
    assert _equal(None, None)
    assert not _equal(None, 1.0)
    a = np.ma.array([1.0, 2.0, 3.0], mask=[False, False, True])
    assert _equal(a, a.copy(), approx=True)
    assert not _equal(a, np.ma.array([1.0, 2.0, 3.0], mask=[False, True, True]), approx=True)
    assert not _equal(a, np.array([1.0, 2.0, 3.0]), approx=True)
    assert _equal((1, 9), (1.0, 9.0 + 1e-9), approx=True)
    assert not _equal((1, 9), (1, 8), approx=True)
