'''
FWHM estimators.
'''

from math import log
import numpy as np
import pytest
import rft1d
import spm1d
from spm1d.geom._smoothness import estimate_fwhm


FWHM   = 10.0
Q      = 101
J      = 8       # edf = 7 after removing the mean
NITER  = 200
_4log2 = 4 * log(2)


def _residuals(seed=0, J=J, Q=Q, fwhm=FWHM):
    y = rft1d.random.randn1d(J, Q, fwhm, pad=True)
    return y - y.mean(axis=0)


def _fwhm_spm_est_smoothness(e, edf):
    '''spm_est_smoothness.m, D=1, all residuals supplied.'''
    n    = e.shape[0]
    rss  = (e**2).sum(axis=0)
    u    = e * np.sqrt(edf) / np.sqrt(rss)       # standardized residuals
    L    = (np.diff(u, axis=1)**2).sum(axis=0)
    L    = (L / n) * (n / edf)                   # average over images, then SPM's df scaling
    rpn  = np.sqrt(L / _4log2)
    return 1 / rpn[np.isfinite(rpn)].mean()


def _mean_estimate(method, seed):
    np.random.seed(seed)
    return np.mean([estimate_fwhm(_residuals(), method=method) for _ in range(NITER)])


def test_default_is_taylor2007():
    np.random.seed(0)
    e = _residuals()
    assert estimate_fwhm(e) == estimate_fwhm(e, method='taylor2007')


def test_taylor2007_equals_spm_est_smoothness():
    rng = np.random.default_rng(7)
    np.random.seed(7)
    for _ in range(10):
        j = int(rng.integers(4, 30))
        q = int(rng.integers(50, 200))
        w = float(rng.uniform(3, 25))
        e = _residuals(J=j, Q=q, fwhm=w)
        assert estimate_fwhm(e, method='taylor2007') == pytest.approx(
            _fwhm_spm_est_smoothness(e, j - 1), rel=1e-12)


@pytest.mark.parametrize('seed', [0, 1, 2])
def test_taylor2007_is_unbiased(seed):
    assert _mean_estimate('taylor2007', seed) == pytest.approx(FWHM, abs=0.4)


@pytest.mark.parametrize('seed', [0, 1, 2])
def test_spm1d_v04_is_biased_low(seed):
    m = _mean_estimate('spm1d-v04', seed)
    assert 9.0 < m < 9.6


def test_unknown_method_raises():
    with pytest.raises(ValueError):
        estimate_fwhm(_residuals(), method='rft1d')


def test_fwhm_method_reaches_the_spm():
    np.random.seed(11)
    y0 = rft1d.random.randn1d(8, Q, 15.0, pad=True)
    y1 = rft1d.random.randn1d(8, Q, 15.0, pad=True)
    a  = spm1d.stats.ttest2(y0, y1)
    b  = spm1d.stats.ttest2(y0, y1, _fwhm_method='spm1d-v04')
    assert a.fwhm != b.fwhm
    assert b.fwhm < a.fwhm
    assert a.fwhm == pytest.approx(
        estimate_fwhm(a.residuals, method='taylor2007'), rel=1e-12)
    assert b.fwhm == pytest.approx(
        estimate_fwhm(b.residuals, method='spm1d-v04'), rel=1e-12)
