'''
The validator imposes the known smoothness through rft1d.
'''
import numpy as np
import pytest
import rft1d
import spm1d
from spm1d.util._val import FPRValidator


@pytest.fixture(scope='module')
def field():
    np.random.seed( 3 )
    return rft1d.randn1d( 10, 101, 20, pad=True )


def test_inference_refuses_a_known_fwhm(field):
    t = spm1d.stats.ttest( field )
    with pytest.raises( Exception, match='fwhm' ):
        t.inference( 0.05, fwhm=20 )
    with pytest.raises( Exception, match='fwhm' ):
        t.inference( 0.05, method='perm', nperm=20, fwhm=20 )
    A, B = np.repeat( [0, 1, 2], 4 ), np.tile( [0, 1], 6 )
    y    = rft1d.randn1d( 12, 101, 20, pad=True )
    with pytest.raises( Exception, match='fwhm' ):
        spm1d.stats.anova2( y, A, B, cov_model='iid' ).inference( 0.05, fwhm=20 )


def test_inference_uses_the_estimate(field):
    t  = spm1d.stats.ttest( field )
    ti = t.inference( 0.05 )
    assert ti.fwhm == pytest.approx( t.fwhm )
    assert ti.zc == pytest.approx( rft1d.t.isf( 0.025, 9, 101, t.fwhm ) )


def test_validator_thresholds_with_rft1d_at_the_known_fwhm(field):
    from spm1d.util._val._validators import _KnownSmoothnessResult
    t = spm1d.stats.ttest( field )
    r = _KnownSmoothnessResult( t, 0.05, 20 )
    assert r.zc == pytest.approx( rft1d.t.isf( 0.025, 9, 101, 20 ) )
    assert r.zmax == pytest.approx( np.abs( t.z ).max() )
    assert r.p_zmax == pytest.approx( min( 1, 2 * rft1d.t.sf( r.zmax, 9, 101, 20 ) ) )
    assert r.h0reject == (r.zmax > r.zc)
    assert t.fwhm != pytest.approx( 20 )                           # the SPM's estimate is untouched
    A  = np.repeat( [0, 1, 2], 4 )
    F  = spm1d.stats.anova1( rft1d.randn1d( 12, 101, 20, pad=True ), A, cov_model='iid' )
    r  = _KnownSmoothnessResult( F, 0.05, 20 )
    assert r.zc == pytest.approx( rft1d.f.isf( 0.05, (2, 9), 101, 20 ) )
    assert r.p_zmax == pytest.approx( rft1d.f.sf( F.z.max(), (2, 9), 101, 20 ) )


def test_validator_requires_the_known_fwhm_for_1d_data():
    fn, rng = (lambda y: spm1d.stats.ttest( y )), (lambda: rft1d.randn1d( 8, 101, 20, pad=True ))
    v = FPRValidator( fn, rng )
    with pytest.raises( ValueError, match='known smoothness' ):
        v.sim( niter=3, progress_bar=False )
    v = FPRValidator( fn, rng, fwhm=20 )
    v.sim( niter=3, progress_bar=False )
    assert v.fpr is not None
    v = FPRValidator( fn, rng, fwhm=20, valtype='p' )
    v.sim( niter=3, progress_bar=False )
    assert v.fpr is not None


def test_validator_does_not_need_it_for_0d_data():
    v = FPRValidator( lambda y: spm1d.stats.ttest( y ), lambda: np.random.randn( 8 ) )
    v.sim( niter=3, progress_bar=False )
    assert v.fpr is not None


def test_val_functions_pass_the_known_fwhm():
    from spm1d.util._val._ui import val_ttest
    v = val_ttest( 8, Q=101, fwhm=20, niter=3, valtype='h0', progress_bar=False )
    assert v.fwhm == 20


@pytest.mark.parametrize( 'dirn', [0, 1, -1] )
def test_zmax_is_on_the_scale_of_zc(field, dirn):
    ti = spm1d.stats.ttest( field - 0.6 ).inference( 0.05, dirn=dirn )
    z  = np.asarray( ti.z )
    expected = {0: np.abs(z).max(), 1: z.max(), -1: -z.min()}[ dirn ]
    assert ti.zmax == pytest.approx( expected )
    assert ti.zmax == ti._iresults.zmax
    assert (ti.zmax > ti.zc) == bool( ti.h0reject )


def test_zmax_is_not_defined_on_the_field(field):
    assert not hasattr( spm1d.stats.ttest( field ), 'zmax' )


def test_wilks_results_are_labelled(field):
    y  = np.random.default_rng( 0 ).standard_normal( (18, 3) )
    A  = np.repeat( [0, 1, 2], 6 )
    M  = spm1d.stats.manova1( y, A )
    assert repr( M ).splitlines()[0] == "SPM{F} (Wilks' Λ) (0D)"
    assert M.iswilks and not M.isanova
    FF = spm1d.stats.manova2( y, A, np.tile( [0, 1], 9 ) )
    assert "STAT     : F (Wilks' Λ)" in repr( FF )
    assert "STAT     : F\n" in repr( spm1d.stats.anova2( y[:, 0], A, np.tile( [0, 1], 9 ), cov_model='iid' ) )
    assert repr( spm1d.stats.hotellings( y ) ).splitlines()[0] == 'SPM{T2} (0D)'
