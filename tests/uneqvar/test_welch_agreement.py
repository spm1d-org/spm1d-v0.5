'''
ttest2 against Welch's unequal-variance t test.
'''

import numpy as np
import pytest
from scipy import stats

import spm1d


SHAPES = [(12, 12, 1.0), (12, 12, 3.0), (10, 10, 2.0),
          (8, 16, 3.0), (16, 8, 3.0), (5, 20, 4.0), (20, 5, 4.0), (6, 30, 2.0)]


def _t(spm):
    return float(np.ravel(spm.z)[0])


@pytest.mark.parametrize('n0,n1,sd1', SHAPES)
@pytest.mark.parametrize('seed', range(5))
def test_default_agrees_with_welch(n0, n1, sd1, seed):
    rng = np.random.default_rng(seed)
    y0  = rng.standard_normal(n0)
    y1  = rng.standard_normal(n1) * sd1
    t   = _t( spm1d.stats.ttest2(y0, y1) )
    assert t == pytest.approx( stats.ttest_ind(y0, y1, equal_var=False).statistic,
                               rel=1e-9 )


@pytest.mark.parametrize('n0,n1,sd1', SHAPES)
def test_unstructured_is_the_default(n0, n1, sd1):
    rng = np.random.default_rng(0)
    y0  = rng.standard_normal(n0)
    y1  = rng.standard_normal(n1) * sd1
    assert _t( spm1d.stats.ttest2(y0, y1) ) \
        == _t( spm1d.stats.ttest2(y0, y1, cov_model='unstructured') )


@pytest.mark.parametrize('seed', range(5))
def test_iid_still_agrees_with_the_pooled_t(seed):
    rng = np.random.default_rng(seed)
    y0  = rng.standard_normal(12)
    y1  = rng.standard_normal(12)
    t   = _t( spm1d.stats.ttest2(y0, y1, cov_model='iid') )
    assert t == pytest.approx( stats.ttest_ind(y0, y1, equal_var=True).statistic,
                               rel=1e-9 )


def test_balanced_designs_were_already_right():
    rng = np.random.default_rng(0)
    y0  = rng.standard_normal(12)
    y1  = rng.standard_normal(12) * 3.0
    assert _t( spm1d.stats.ttest2(y0, y1) ) == pytest.approx(0.871067, abs=1e-6)
