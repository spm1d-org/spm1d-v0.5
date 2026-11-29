'''
spm_pinv.
'''

import warnings

import numpy as np
import pytest

import spm1d
from spm1d._la import spm_pinv


pytestmark = pytest.mark.filterwarnings( 'ignore:(?s).*equivalent to a paired t test.*:spm1d.exceptions.SPM1DUserWarning' )


def _labels(k, nsubj):
    A = np.array(sum([[i] * nsubj for i in range(k)], []))
    S = np.array(list(range(nsubj)) * k)
    return A, S


def _z(spm):
    spm = spm[0] if hasattr(spm, '__iter__') else spm
    return float(np.ravel(spm.z)[0])


def _df(spm):
    spm = spm[0] if hasattr(spm, '__iter__') else spm
    return tuple(float(v) for v in np.ravel(spm.df))


def test_a_noise_direction_is_suppressed_not_inverted():
    A   = np.diag([3.0, 2.0, 1.22e-14])
    P   = spm_pinv(A)
    assert abs(P[2, 2]) < 1.0                  # suppressed
    assert abs(np.linalg.pinv(A)[2, 2]) > 1e13 # inverted


def test_genuine_directions_are_left_alone():
    A = np.diag([3.0, 2.0, 1.22e-14])
    assert np.allclose( (spm_pinv(A) @ A)[:2, :2], np.eye(2) )


def test_it_agrees_with_pinv_when_nothing_is_near_the_floor():
    rng = np.random.default_rng(0)
    A   = rng.standard_normal((6, 4))
    assert np.allclose( spm_pinv(A), np.linalg.pinv(A) )


def test_an_empty_matrix_returns_the_transposed_shape():
    assert spm_pinv( np.zeros((0, 3)) ).shape == (3, 0)


@pytest.mark.filterwarnings('ignore::spm1d.exceptions.SPM1DDimensionWarning')
@pytest.mark.parametrize('nsubj', [6, 9, 15])
def test_two_levels_gives_the_exact_answer(nsubj):
    A, S = _labels(2, nsubj)
    for seed in range(20):
        y  = np.random.default_rng(seed).standard_normal( A.size )
        u  = spm1d.stats.anova1rm(y, A, S, cov_model='unstructured')
        t  = _z( spm1d.stats.ttest_paired(y[:nsubj], y[nsubj:]) )
        assert _df(u) == pytest.approx( (1.0, nsubj - 1.0) ), (nsubj, seed)
        assert _z(u)  == pytest.approx( t ** 2 ),             (nsubj, seed)


@pytest.mark.filterwarnings('ignore::spm1d.exceptions.SPM1DDimensionWarning')
@pytest.mark.parametrize('nsubj', [6, 9, 15])
def test_two_levels_is_no_longer_refused(nsubj):
    from spm1d.exceptions import SPM1DError
    A, S = _labels(2, nsubj)
    for seed in range(20):
        y = np.random.default_rng(seed).standard_normal( A.size )
        try:
            spm1d.stats.anova1rm(y, A, S, cov_model='unstructured')
        except SPM1DError as e:
            pytest.fail('refused at nsubj=%d seed=%d: %s' % (nsubj, seed, e))


@pytest.mark.parametrize('k,nsubj', [(3, 9), (4, 9)])
def test_more_levels_still_correct_and_returned(k, nsubj):
    A, S = _labels(k, nsubj)
    for seed in range(10):
        y  = np.random.default_rng(seed).standard_normal( A.size )
        u  = spm1d.stats.anova1rm(y, A, S, cov_model='unstructured')
        d  = _df(u)
        assert np.isfinite( _z(u) ) and _z(u) >= 0,  (k, nsubj, seed)
        assert 1.0 <= d[0] <= k - 1,                 (k, nsubj, seed, d)
        assert d[1] == pytest.approx( d[0] * (nsubj - 1) ), (k, nsubj, seed, d)


def test_an_overflowing_gram_product_is_silent_and_still_correct():
    A = np.array([[1e200, 1e200], [1e200, -1e200]])
    assert np.all( np.isfinite(A) )                    # the INPUT is finite
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        X = spm_pinv(A)
    assert [str(x.message) for x in w] == []
    assert np.all( np.isfinite(X) )
    assert np.allclose( X, spm_pinv(A, tol=0.0) )
    assert np.allclose( A @ X @ A, A, rtol=1e-12 )
