'''
Regression tests for small defects.
'''

import numpy as np
import pytest

import spm1d
from spm1d.exceptions import SPM1DError


def test_sw_returns_w_and_p():
    rng  = np.random.default_rng(0)
    w, p = spm1d.util._normality.sw.residuals( rng.normal(size=20) )
    assert isinstance(w, float) and isinstance(p, float)
    assert 0 < w <= 1
    assert 0 <= p <= 1


def test_sw_1d_returns_node_wise_arrays():
    rng  = np.random.default_rng(1)
    w, p = spm1d.util._normality.sw.residuals( rng.normal(size=(20, 31)) )
    assert w.shape == (31,)
    assert p.shape == (31,)
    assert np.all( (w > 0) & (w <= 1) )
    assert np.all( (p >= 0) & (p <= 1) )


def test_sw_detects_non_normality():
    rng = np.random.default_rng(2)
    _, p_normal = spm1d.util._normality.sw.residuals( rng.normal(size=(30, 21)) )
    _, p_skewed = spm1d.util._normality.sw.residuals( rng.exponential(size=(30, 21)) )
    assert np.median( p_skewed ) < 0.01
    assert np.median( p_normal ) > 0.05


def test_sw_old_location_warns_and_forwards():
    import warnings
    rng = np.random.default_rng(3)
    y   = rng.normal(size=(20, 11))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        w_old, p_old = spm1d.stats.normality.sw.residuals( y )
    assert any( issubclass(x.category, DeprecationWarning) and 'test_normality' in str(x.message)  for x in w )
    w_new, p_new = spm1d.util._normality.sw.residuals( y )
    assert np.allclose( w_old, w_new ) and np.allclose( p_old, p_new )


def test_sw_per_procedure_wrappers_are_live_shims_now():
    import warnings
    from spm1d.stats.normality import sw
    rng = np.random.default_rng(4)
    y   = rng.normal(size=(12, 11))
    A   = np.repeat(np.arange(3), 4)
    for name in ('anova1', 'anova2', 'anova3', 'anova2rm', 'regress', 'ttest2'):
        assert hasattr(sw, name), name
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        ww, pp = sw.anova1(y, A)
    assert ww.shape == (11,)
    assert any(issubclass(x.category, DeprecationWarning) for x in w)


def _ancova_data(J=30, k=3, seed=0, Q=None):
    rng = np.random.default_rng(seed)
    A   = np.array( sum([[i] * (J // k)  for i in range(k)], []) )
    x   = rng.normal(size=J)
    y   = rng.normal(size=J if (Q is None) else (J, Q))
    if Q is None:
        y = y + 0.8 * x
    else:
        y = y + 0.8 * x[:, None]
    return y, A, x


def _glm_equivalent(y, A, x, k=3):
    J = A.size
    X = np.zeros( (J, k + 1) )
    for i in range(k):
        X[A == i, i] = 1
    X[:, k] = x - x.mean()
    C = np.zeros( (k + 1, k - 1) )
    for i in range(k - 1):
        C[i,     i] =  1
        C[i + 1, i] = -1
    return spm1d.stats.glm(y, X, C)


@pytest.mark.parametrize('Q', [None, 31])
def test_ancova_is_the_hand_built_glm(Q):
    y, A, x = _ancova_data(Q=Q)
    a = spm1d.stats.ancova(y, A, x, cov_model='iid')
    b = _glm_equivalent(y, A, x)
    assert np.allclose( np.asarray(a.z), np.asarray(b.z) )
    assert tuple(int(v) for v in a.df) == tuple(int(v) for v in b.df)


def test_ancova_adjusts_for_the_covariate():
    rng = np.random.default_rng(7)
    A   = np.array([0] * 15 + [1] * 15)
    x   = rng.normal(size=30) + 3.0 * A          # covariate differs by group
    y   = rng.normal(size=30) * 0.3 + 2.0 * x    # y depends only on x
    with pytest.warns(UserWarning, match='two levels'):
        spm_unadjusted = spm1d.stats.anova1(y, A, cov_model='iid')
    p_unadjusted = float( spm_unadjusted.inference(0.05).p )
    p_adjusted   = float( spm1d.stats.ancova(y, A, x, cov_model='iid').inference(0.05).p )
    assert p_unadjusted < 0.01      # anova1 sees a large group difference
    assert p_adjusted   > 0.05      # ancova does not, once x is accounted for


def test_ancova_refuses_a_constant_or_mismatched_covariate():
    y, A, x = _ancova_data()
    with pytest.raises(SPM1DError, match='does not vary'):
        spm1d.stats.ancova(y, A, np.ones(A.size))
    with pytest.raises(SPM1DError, match='must agree'):
        spm1d.stats.ancova(y, A, x[:-1])


def test_ancova_is_exported():
    assert callable( spm1d.stats.ancova )


def test_io_tests_do_not_write_into_the_working_tree():
    import os, sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'io'))
    import _ioutil
    d = _ioutil._init_wd()
    try:
        assert os.path.isdir(d)
        repo = os.path.abspath( os.path.join(os.path.dirname(__file__), '..', '..') )
        assert not os.path.abspath(d).startswith(repo)
    finally:
        _ioutil._clean_wd()
    assert not os.path.exists(d)
