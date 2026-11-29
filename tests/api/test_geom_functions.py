'''
spm1d.geom functions not tested elsewhere.
'''

import numpy as np
import pytest
from scipy import ndimage

import rft1d
import spm1d
from spm1d import geom
from spm1d.exceptions import SPM1DError


J, Q, I = 200, 101, 3
FWHM    = 20.0


@pytest.fixture(scope='module')
def r():
    np.random.seed(0)
    return np.dstack( [rft1d.randn1d(J, Q, FWHM, pad=True) for _ in range(I)] )


@pytest.mark.parametrize('b', [
    [1, 1, 0, 0, 1, 0, 1, 1],
    [0, 1, 1, 0, 0, 1, 0, 0],
    [1, 0, 0, 0, 0, 0, 0, 1],
    [0, 0, 0, 0],
    [1, 1, 1, 1],
])
def test_bwlabel_agrees_with_scipy(b):
    b      = np.array( b, dtype=bool )
    L, n   = geom.bwlabel( b )
    L0, n0 = ndimage.label( b )
    assert n == n0
    assert np.array_equal( L, L0 )


def test_bwlabel_merge_wrapped():
    b    = np.array( [1, 1, 0, 0, 1, 0, 1, 1], dtype=bool )
    L, n = geom.bwlabel( b, merge_wrapped=True )
    assert n == 2
    assert np.array_equal( L, [1, 1, 0, 0, 2, 0, 1, 1] )


def test_bwlabel_merge_wrapped_needs_both_ends():
    b    = np.array( [1, 1, 0, 0, 1, 0, 1, 0], dtype=bool )
    L, n = geom.bwlabel( b, merge_wrapped=True )
    assert n == 3
    assert np.array_equal( L, [1, 1, 0, 0, 2, 0, 3, 0] )


@pytest.mark.parametrize('d', [1, 2, 3])
def test_lkc2resels(d):
    assert geom.lkc2resels( 8.0, d=d ) == pytest.approx( 8.0 * (4 * np.log(2))**(-d / 2) )


@pytest.mark.parametrize('d', [1, 2, 3])
def test_resels2lkc_inverts_lkc2resels(d):
    assert geom.resels2lkc( geom.lkc2resels( 8.0, d=d ), d=d ) == pytest.approx( 8.0 )


def test_lkc_conversions_agree_with_fwhm():
    lkc = geom.fwhm2lkc( FWHM, Q )
    assert geom.lkc2resels( lkc ) == pytest.approx( (Q - 1) / FWHM )
    assert geom.resels2lkc( (Q - 1) / FWHM ) == pytest.approx( lkc )


def test_estimate_fwhm_mv_recovers_known_smoothness(r):
    assert geom.estimate_fwhm_mv( r ) == pytest.approx( FWHM, rel=0.1 )


def test_estimate_fwhm_mv_one_component_agrees_with_univariate(r):
    r1 = r[:, :, :1]
    assert geom.estimate_fwhm_mv( r1 ) == pytest.approx( geom.estimate_fwhm( r1[:, :, 0] ), rel=1e-6 )


def test_estimate_fwhm_mv_v04_is_mean_over_components(r):
    expected = np.mean( [geom.estimate_fwhm( r[:, :, i], method='spm1d-v04' ) for i in range(I)] )
    assert geom.estimate_fwhm_mv( r, method='spm1d-v04' ) == pytest.approx( expected )


def test_estimate_fwhm_mv_unknown_method(r):
    with pytest.raises( SPM1DError, match='Unknown method' ):
        geom.estimate_fwhm_mv( r, method='taylor2007' )


def test_resel_counts_mv_whole_domain(r):
    r0, r1 = geom.resel_counts_mv( r, fwhm=FWHM )
    assert r0 == 1
    assert r1 == pytest.approx( (Q - 1) / FWHM )


def test_resel_counts_mv_element_based(r):
    r0, r1 = geom.resel_counts_mv( r, fwhm=FWHM, element_based=True )
    assert r0 == 1
    assert r1 == pytest.approx( Q / FWHM )


def test_resel_counts_mv_roi(r):
    roi        = np.zeros( Q, dtype=bool )
    roi[10:30] = True
    roi[60:80] = True
    r0, r1     = geom.resel_counts_mv( r, fwhm=FWHM, roi=roi )
    assert r0 == 2
    assert r1 == pytest.approx( (40 - 2) / FWHM )


def test_resel_counts_mv_excludes_all_zero_nodes(r):
    rr            = r.copy()
    rr[:, 40:50]  = 0
    r0, r1        = geom.resel_counts_mv( rr, fwhm=FWHM )
    assert r0 == 2
    assert r1 == pytest.approx( (Q - 10 - 2) / FWHM )


def test_resel_counts_mv_agrees_with_univariate(r):
    assert geom.resel_counts_mv( r, fwhm=FWHM ) == geom.resel_counts( r[:, :, 0], fwhm=FWHM )
