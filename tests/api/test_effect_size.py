'''
SPM.effect_size().
'''

import numpy as np
import pytest
import rft1d

import spm1d
from spm1d.exceptions import SPM1DError
from spm1d._results.effectsize import EffectSize, _hedges_J


A_3 = np.repeat(np.arange(3), 6)


def _two_sample(n0=10, n1=12, shift=1.0, seed=0):
    rng = np.random.default_rng(seed)
    return rng.standard_normal(n0), rng.standard_normal(n1) + shift


def test_d_is_the_contrast_in_residual_sd_units():
    y0, y1 = _two_sample()
    spm = spm1d.stats.ttest2( y0, y1, cov_model='iid' )
    es  = spm.effect_size()
    expected = float(spm.z) * np.sqrt( 1 / len(y0) + 1 / len(y1) )
    assert es.d == pytest.approx( expected )


def test_both_d_and_g_are_returned():
    es = spm1d.stats.ttest2( *_two_sample(), cov_model='iid' ).effect_size()
    assert es.d is not None and es.g is not None
    assert abs(es.g) < abs(es.d)          # the correction shrinks it


def test_g_is_d_times_the_hedges_factor():
    spm = spm1d.stats.ttest2( *_two_sample(), cov_model='iid' )
    es  = spm.effect_size()
    assert es.g == pytest.approx( es.d * _hedges_J(spm.df[1]) )


def test_the_correction_matters_at_small_n_and_not_at_large():
    assert abs(1 - _hedges_J(8))   > 0.05
    assert abs(1 - _hedges_J(500)) < 0.002


def test_the_correction_is_exact_not_the_common_approximation():
    for v in (8.0, 18.0, 30.0):
        approx = 1.0 - 3.0 / (4.0 * v - 1.0)
        assert _hedges_J(v) != pytest.approx( approx, rel=1e-6 )
    assert _hedges_J(18.0) == pytest.approx( 0.957646427024, rel=1e-9 )


def test_g_matches_the_reference_implementation_on_sleep():
    extra = np.array([0.7, -1.6, -0.2, -1.2, -0.1, 3.4, 3.7, 0.8, 0.0, 2.0,
                      1.9, 0.8, 1.1, 0.1, -0.1, 4.4, 5.5, 1.6, 4.6, 3.4])
    es = spm1d.stats.ttest2( extra[:10], extra[10:], cov_model='iid' ).effect_size()
    assert es.d == pytest.approx( -0.83218108135,  rel=1e-9 )
    assert es.g == pytest.approx( -0.796935239191, rel=1e-9 )


def test_classical_and_model_agree_under_iid():
    spm = spm1d.stats.ttest2( *_two_sample(), cov_model='iid' )
    assert spm.effect_size().d == pytest.approx(
           spm.effect_size(from_model=True).d )


def test_classical_and_model_differ_under_unequal_variance():
    rng = np.random.default_rng(1)
    y0  = rng.standard_normal(10) * 3.0
    y1  = rng.standard_normal(14) * 0.5 + 1
    spm = spm1d.stats.ttest2( y0, y1, cov_model='unstructured' )
    a, b = spm.effect_size(), spm.effect_size(from_model=True)
    assert not np.isclose( a.d, b.d )


def test_the_standardiser_is_named():
    spm = spm1d.stats.ttest2( *_two_sample(), cov_model='iid' )
    assert spm.effect_size().standardizer == 'classical'
    assert spm.effect_size(from_model=True).standardizer == 'model'


def test_partial_eta_squared_from_f_and_its_df():
    y   = np.random.default_rng(0).standard_normal(18) + np.repeat([0, 0, 1.5], 6)
    spm = spm1d.stats.anova1( y, A_3, cov_model='iid' )
    es  = spm.effect_size()
    v0, v1 = spm.df
    assert es.eta2p == pytest.approx( v0 * float(spm.z) / (v0 * float(spm.z) + v1) )
    assert es.name == 'partial eta squared'


def test_omega_squared_is_smaller_than_eta_squared():
    y   = np.random.default_rng(0).standard_normal(18) + np.repeat([0, 0, 1.5], 6)
    es  = spm1d.stats.anova1( y, A_3, cov_model='iid' ).effect_size()
    assert es.omega2 < es.eta2


def test_one_per_effect_for_a_multi_effect_design():
    y  = np.random.default_rng(0).standard_normal(18)
    B  = np.tile( np.repeat(np.arange(2), 3), 3 )
    ee = spm1d.stats.anova2( y, A_3, B, cov_model='iid' ).effect_size()
    assert len(ee) == 3
    assert all( isinstance(e, EffectSize) for e in ee )


@pytest.mark.parametrize('proc', ['ttest2', 'anova1'])
def test_1d_returns_a_field(proc):
    np.random.seed(0)
    y = rft1d.randn1d(18, 101, 10.0, pad=True)
    spm = (spm1d.stats.ttest2( y[:9], y[9:], cov_model='iid' ) if proc == 'ttest2'
           else spm1d.stats.anova1( y, A_3, cov_model='iid' ))
    es = spm.effect_size()
    assert np.shape( es.z ) == (101,)
    assert es.dim == 1


def test_the_roi_is_ignored():
    np.random.seed(0)
    y   = rft1d.randn1d(18, 101, 10.0, pad=True)
    roi = np.zeros(101, bool);  roi[:20] = True
    spm = spm1d.stats.anova1( y, A_3, cov_model='iid' )
    a   = spm.effect_size()
    spm.inference(0.05, roi=roi)
    b   = spm.effect_size()
    assert np.allclose( a.z, b.z, equal_nan=True )
    assert np.shape( b.z ) == (101,)


def test_it_does_not_need_inference():
    spm = spm1d.stats.ttest2( *_two_sample(), cov_model='iid' )
    assert spm.effect_size() is not None


def test_what_was_computed_travels_with_the_number():
    es = spm1d.stats.ttest2( *_two_sample(), cov_model='iid' ).effect_size()
    assert es.name == "Cohen's d"
    s = repr( es )
    assert "Cohen's d" in s and 'classical' in s and 'g' in s


def test_hotellings2_gives_the_mahalanobis_distance():
    rng    = np.random.default_rng( 4 )
    y0, y1 = rng.standard_normal( (12, 3) ) + 0.8, rng.standard_normal( (16, 3) )
    T      = spm1d.stats.hotellings2( y0, y1 )
    es     = T.effect_size()
    n0, n1 = 12, 16
    S      = ((n0 - 1) * np.cov( y0, rowvar=False ) + (n1 - 1) * np.cov( y1, rowvar=False )) / (n0 + n1 - 2)
    dm     = y0.mean( 0 ) - y1.mean( 0 )
    D      = np.sqrt( dm @ np.linalg.solve( S, dm ) )
    assert es.name == 'Mahalanobis D' and es.D == pytest.approx( D )
    assert float( T.z ) == pytest.approx( n0 * n1 / (n0 + n1) * D ** 2 )
    assert es.eta2p == pytest.approx( float(T.z) / (float(T.z) + 26) )
    assert es.d is None and es.wilks is None


def test_one_sample_and_paired_hotellings_use_1_over_n():
    rng = np.random.default_rng( 5 )
    y   = rng.standard_normal( (10, 3) ) + 0.5
    T   = spm1d.stats.hotellings( y )
    assert T.effect_size().D == pytest.approx( np.sqrt( float(T.z) / 10 ) )
    y1  = rng.standard_normal( (10, 3) )
    Tp  = spm1d.stats.hotellings_paired( y, y1 )
    assert Tp.effect_size().D == pytest.approx( np.sqrt( float(Tp.z) / 10 ) )


def test_wilks_effects_give_multivariate_partial_eta_squared():
    rng  = np.random.default_rng( 6 )
    y, A = rng.standard_normal( (24, 3) ), np.repeat( [0, 1, 2], 8 )
    M    = spm1d.stats.manova1( y, A )
    es   = M.effect_size()
    s    = np.sqrt( (9 * 4 - 4) / (9 + 4 - 5) )                   # p = 3, q = 2
    assert es.name == 'multivariate partial eta squared'
    assert es.eta2p == pytest.approx( 1 - float(M.fit.wilks) ** (1 / s) )
    assert es.wilks == pytest.approx( float(M.fit.wilks) )
    C    = spm1d.stats.cca( y, rng.standard_normal( 24 ) )          # one column:  1 - lambda = r2
    assert C.effect_size().z == pytest.approx( 1 - float(C.fit.wilks) )
    FF   = spm1d.stats.manova2( y, np.repeat( [0, 1], 12 ), np.tile( [0, 1, 2], 8 ) )
    assert len( FF.effect_size() ) == 3


def test_multivariate_effect_size_in_1d():
    rng  = np.random.default_rng( 7 )
    y    = rng.standard_normal( (20, 41, 3 ) )
    es   = spm1d.stats.hotellings2( y[:10], y[10:] ).effect_size()
    assert es.dim == 1 and es.D.shape == (41,) and np.all( es.D >= 0 )
    es   = spm1d.stats.manova1( y, np.repeat( [0, 1, 2], [7, 7, 6] ) ).effect_size()
    assert es.eta2p.shape == (41,) and np.all( (es.eta2p >= 0) & (es.eta2p <= 1) )


def test_an_integer_contrast_matrix_works():
    from spm1d._la import rank
    Ci = np.array([[1, -1, 0, 0], [0, 1, -1, 0]]).T
    assert rank( Ci ) == rank( Ci.astype(float) ) == 2

    rng = np.random.default_rng(0)
    J   = 30
    A   = np.repeat(np.arange(3), 10)
    y   = rng.standard_normal(J)
    x   = rng.standard_normal(J);  x -= x.mean()
    X   = np.zeros((J, 4))
    for i in range(3):
        X[A == i, i] = 1
    X[:, 3] = x
    a = spm1d.stats.glm( y, X, Ci )
    b = spm1d.stats.glm( y, X, Ci.astype(float) )
    assert float(a.z) == pytest.approx( float(b.z) )
    assert a.df == b.df
