'''
Multivariate procedures for 1D data.
'''

import numpy as np
import pytest

import spm1d
from spm1d.exceptions import SPM1DError

v4    = pytest.importorskip('spm1d_v4')
rft1d = pytest.importorskip('rft1d')


def mvdata(J, Q=101, I=3, fwhm=15.0, seed=0):
    np.random.seed(seed)
    return np.dstack( [rft1d.randn1d(J, Q, fwhm, pad=True)  for _ in range(I)] )


def test_the_per_interval_estimator_sums_to_the_whole_field_one():
    from spm1d.geom._smoothness import (_lkc_per_interval_mv_taylor2008,
                                       _estimate_lkc_mv_taylor2008)
    e = mvdata(12, seed=1)
    v = _lkc_per_interval_mv_taylor2008( e )
    assert v.shape == (e.shape[1] - 1,)
    assert np.isclose( v.sum(), _estimate_lkc_mv_taylor2008(e) )


def test_per_interval_rejects_a_mismatched_method():
    from spm1d.geom._smoothness import resels_per_interval
    e = mvdata(12, seed=2)
    with pytest.raises(ValueError, match='taylor2008'):
        resels_per_interval( e, method='taylor2007' )
    with pytest.raises(ValueError, match='multivariate estimator'):
        resels_per_interval( e[:, :, 0], method='taylor2008' )


def _same_as_v4(a, b, check_smoothness=True):
    assert np.allclose( np.asarray(a.z), np.asarray(b.z) )
    assert np.allclose( np.asarray(a.df, dtype=float),
                        np.asarray(b.df, dtype=float) )
    if check_smoothness:
        assert np.isclose( a.fwhm, b.fwhm )
        assert np.allclose( np.asarray(a.resels, dtype=float),
                            np.asarray(b.resels, dtype=float) )
        assert np.isclose( float(a.inference(0.05).zc),
                           float(b.inference(0.05).zc) )


@pytest.mark.parametrize('seed', range(3))
def test_hotellings_1d_matches_v04(seed):
    y = mvdata(12, seed=seed)
    _same_as_v4( spm1d.stats.hotellings(y, _fwhm_method='spm1d-v04'),
                 v4.stats.hotellings(y) )


@pytest.mark.parametrize('seed', range(3))
def test_hotellings2_1d_matches_v04(seed):
    y0 = mvdata(10, seed=seed)
    y1 = mvdata(11, seed=seed + 50)
    _same_as_v4( spm1d.stats.hotellings2(y0, y1, _fwhm_method='spm1d-v04'),
                 v4.stats.hotellings2(y0, y1) )


@pytest.mark.parametrize('seed', range(3))
def test_hotellings_paired_1d_matches_v04(seed):
    y0 = mvdata(9, seed=seed)
    y1 = mvdata(9, seed=seed + 70)
    _same_as_v4( spm1d.stats.hotellings_paired(y0, y1, _fwhm_method='spm1d-v04'),
                 v4.stats.hotellings_paired(y0, y1) )


def _same_wilks_as_v4(a, b):
    '''Wilks' chi-square field and smoothness agree with v0.4.'''
    assert a.STAT == 'F'
    assert np.allclose( np.asarray(a.fit.wilks_x2), np.asarray(b.z) )
    assert np.isclose( a.fwhm, b.fwhm )
    assert np.allclose( np.asarray(a.resels, dtype=float), np.asarray(b.resels, dtype=float) )


@pytest.mark.parametrize('seed', range(3))
def test_manova1_1d_matches_v04(seed):
    y = mvdata(24, seed=seed)
    A = np.array([0]*8 + [1]*8 + [2]*8)
    _same_wilks_as_v4( spm1d.stats.manova1(y, A, _fwhm_method='spm1d-v04'),
                       v4.stats.manova1(y, A) )


@pytest.mark.parametrize('seed', range(3))
def test_cca_1d_matches_v04(seed):
    y = mvdata(20, seed=seed)
    x = np.arange(20.0)
    _same_wilks_as_v4( spm1d.stats.cca(y, x, _fwhm_method='spm1d-v04'),
                       v4.stats.cca(y, x) )


def test_the_statistic_is_identical_under_the_default_estimator():
    y = mvdata(12, seed=4)
    a = spm1d.stats.hotellings(y)
    b = spm1d.stats.hotellings(y, _fwhm_method='spm1d-v04')
    assert np.allclose( np.asarray(a.z), np.asarray(b.z) )
    assert not np.isclose( a.fwhm, b.fwhm )


def test_roi_is_honoured_and_narrows_the_search():
    y   = mvdata(12, seed=5)
    roi = np.zeros(101, dtype=bool); roi[20:60] = True
    whole = spm1d.stats.hotellings(y).inference(0.05)
    part  = spm1d.stats.hotellings(y).inference(0.05, roi=roi)
    assert np.asarray(part.resels, dtype=float)[1] < np.asarray(whole.resels, dtype=float)[1]
    assert float(part.zc) < float(whole.zc)


@pytest.mark.parametrize('proc,args', [
    ('hotellings',  ()),
    ('manova1',     (np.array([0]*8 + [1]*8 + [2]*8),)),
])
def test_1d_no_longer_raises(proc, args):
    y = mvdata(24, seed=6)
    spm = getattr(spm1d.stats, proc)( y, *args )
    assert spm.dim == 1
    assert np.asarray(spm.z).shape == (101,)


def test_a_real_1d_effect_is_detected():
    y = mvdata(15, seed=7)
    y[:, 40:60, :] += 2.0
    assert spm1d.stats.hotellings(y).inference(0.05).h0reject


def test_malformed_1d_input_is_still_refused():
    with pytest.raises(SPM1DError, match='two vector'):
        spm1d.stats.hotellings( mvdata(12, I=1, seed=8) )
