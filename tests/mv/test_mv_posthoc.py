'''
Post hoc tests for the multivariate procedures.
'''
import numpy as np
import pytest
import spm1d
from spm1d.exceptions import SPM1DError, SPM1DPostHocError, SPM1DAttributeError
from spm1d._results import SPMPostHocListMV


def _two(J0=12, J1=10, Q=None, I=3, seed=0):
    rng = np.random.RandomState( seed )
    shp = (Q, I) if Q else (I,)
    y0  = rng.randn( J0, *shp )
    y1  = rng.randn( J1, *shp ) + np.linspace( 1.5, 3.5, I )        # a clear effect:  posthoc() needs a rejected omnibus test
    return y0, y1


def _groups(k=3, n=9, Q=None, I=3, seed=0):
    rng = np.random.RandomState( seed )
    shp = (Q, I) if Q else (I,)
    y   = np.concatenate( [rng.randn( n, *shp ) + 3.0 * g for g in range(k)], axis=0 )
    A   = np.repeat( np.arange(k), n )
    return y, A


@pytest.mark.parametrize( 'Q', [None, 51] )
def test_component_t2_is_bounded_by_T2(Q):
    y0, y1 = _two( Q=Q )
    spmi = spm1d.stats.hotellings2( y0, y1 ).inference( 0.05 )
    ph   = spmi.posthoc()
    assert isinstance( ph, SPMPostHocListMV )
    assert ph.labels == ('component 1', 'component 2', 'component 3')
    for t in ph:
        assert t.isinference
        assert np.all( np.asarray(t.z)**2 <= np.asarray(spmi.z) * (1 + 1e-10) )


@pytest.mark.parametrize( 'Q', [None, 51] )
def test_discriminant_attains_T2(Q):
    y0, y1 = _two( Q=Q )
    spmi = spm1d.stats.hotellings2( y0, y1 ).inference( 0.05 )
    a    = spmi.posthoc().loadings
    assert a.shape == ( (Q, 3) if Q else (3,) )
    assert np.allclose( np.sum( a**2, axis=-1 ), 1 )
    p0  = np.einsum( 'j...i,...i->j...', y0, a )
    p1  = np.einsum( 'j...i,...i->j...', y1, a )
    t   = spm1d.stats.ttest2( p1, p0, cov_model='iid' ).z
    assert np.allclose( np.asarray(t)**2, spmi.z, rtol=1e-8 )


def test_component_tests_are_the_univariate_tests():
    y0, y1 = _two()
    ph     = spm1d.stats.hotellings2( y0, y1 ).inference( 0.05 ).posthoc()
    for i, t in enumerate( ph ):
        ref = spm1d.stats.ttest2( y0[:, i], y1[:, i], cov_model='iid' )
        assert float( t.z ) == pytest.approx( float( ref.z ) )
        assert tuple( t.df ) == tuple( ref.df )
    y      = np.random.RandomState( 1 ).randn( 15, 4 ) + 2.0
    ph     = spm1d.stats.hotellings( y ).inference( 0.05 ).posthoc()
    for i, t in enumerate( ph ):
        assert float( t.z ) == pytest.approx( float( spm1d.stats.ttest( y[:, i] ).z ) )
    ya, yb = np.random.RandomState( 2 ).randn( 2, 15, 4 )
    ya    += 2.0
    ph     = spm1d.stats.hotellings_paired( ya, yb ).inference( 0.05 ).posthoc()
    for i, t in enumerate( ph ):
        assert float( t.z ) == pytest.approx( float( spm1d.stats.ttest_paired( ya[:, i], yb[:, i] ).z ) )
    x      = np.linspace( 0, 1, 15 )
    Y      = np.random.RandomState( 3 ).randn( 15, 3 ) + 5.0 * x[:, None]
    ph     = spm1d.stats.cca( Y, x ).inference( 0.05 ).posthoc()
    for i, t in enumerate( ph ):
        assert float( t.z ) == pytest.approx( float( spm1d.stats.regress( Y[:, i], x ).z ) )


@pytest.mark.parametrize( 'Q', [None, 51] )
def test_hotellings_posthoc_is_coherent(Q):
    y0, y1 = _two( Q=Q, seed=3 )
    spmi = spm1d.stats.hotellings2( y0, y1 ).inference( 0.05 )
    phi  = spmi.posthoc()
    assert phi.correction == 'omnibus'
    assert phi.zc == pytest.approx( float( spmi.zc ) )
    for t in phi:
        assert float( t.zc ) == pytest.approx( float( np.sqrt( spmi.zc ) ) )
        assert float( t.alpha ) == 0.05
        if Q is None:
            assert (not t.h0reject) or spmi.h0reject
        else:
            over = np.abs( np.asarray(t.z) ) > t.zc
            assert np.all( np.asarray(spmi.z)[over] > spmi.zc )


def test_cca_threshold_maps_the_f_critical_value_exactly():
    x    = np.linspace( 0, 1, 20 )
    Y    = np.random.RandomState( 4 ).randn( 20, 3 ) + 5.0 * x[:, None]
    spmi = spm1d.stats.cca( Y, x ).inference( 0.05 )
    phi  = spmi.posthoc()
    r    = spmi.fit._r
    df1, df2 = spmi.df
    assert phi.zc / r['df_e'] * df2 / df1 == pytest.approx( float( spmi.zc ) )
    assert float( spmi.z ) == pytest.approx( r['lam'][0] * df2 / df1 )
    for t in phi:
        assert float( t.zc ) == pytest.approx( np.sqrt( phi.zc ) )


@pytest.mark.parametrize( 'Q', [None, 41] )
def test_manova_pairs_and_components_are_coherent(Q):
    y, A = _groups( Q=Q, seed=5 )
    spmi = spm1d.stats.manova1( y, A ).inference( 0.05 )
    phi  = spmi.posthoc()
    assert phi.labels == ('A0 - A1', 'A0 - A2', 'A1 - A2')
    assert 'comparisons   :  [list of 3 comparisons]' in repr( phi ) and 'labels' not in repr( phi )
    with pytest.raises( SPM1DPostHocError, match='more than one row' ):
        phi.loadings
    r    = spmi.fit._r
    lam1 = np.asarray( r['lam'] )[..., 0]
    for p in phi:
        assert p.STAT == 'T2'
        assert tuple( p.df ) == ( r['I'], r['df_e'] )
        assert np.all( np.asarray(p.z) <= r['df_e'] * lam1 * (1 + 1e-10) )
        assert float( p.zc ) == pytest.approx( phi.zc )
        over = np.asarray( p.z ) > p.zc
        assert np.all( np.asarray(spmi.z)[over] > spmi.zc )
        sub = p.posthoc()
        assert len( sub ) == 3
        assert sub.zc == pytest.approx( phi.zc )
        assert sub.loadings.shape[-1] == 3
        for t in sub:
            assert float( t.zc ) == pytest.approx( np.sqrt( phi.zc ) )
            assert np.all( np.asarray(t.z)**2 <= np.asarray(p.z) * (1 + 1e-10) )
            assert tuple( t.df ) == ( 1, r['df_e'] )


def test_manova_pair_component_is_the_anova_posthoc_t():
    y, A = _groups( seed=6 )
    pair = spm1d.stats.manova1( y, A ).inference( 0.05 ).posthoc()[0]          # A0 - A1
    sub  = pair.posthoc()
    for i, t in enumerate( sub ):
        ref = spm1d.stats.anova1( y[:, i], A, cov_model='iid' ).inference( 0.05 ).posthoc()[0]
        assert float( t.z ) == pytest.approx( float( ref.z ) )


def test_alpha_is_the_omnibus_alpha():
    y0, y1 = _two( seed=7 )
    spm  = spm1d.stats.hotellings2( y0, y1 )
    a    = spm.inference( 0.01 ).posthoc()
    b    = spm.inference( 0.05 ).posthoc()
    assert a.zc > b.zc
    assert all( float(t.alpha) == 0.01 for t in a )


def test_pc_adj_is_the_p_of_the_threshold():
    import rft1d
    y0, y1 = _two( seed=8 )
    phi = spm1d.stats.hotellings2( y0, y1 ).inference( 0.05 ).posthoc()
    for t in phi:
        assert phi._pc_adj( t ) == pytest.approx( 2 * rft1d.t.sf0d( float(t.zc), t.df[1] ) )
    y, A = _groups( seed=9 )
    phi = spm1d.stats.manova1( y, A ).inference( 0.05 ).posthoc()
    for p in phi:
        assert phi._pc_adj( p ) == pytest.approx( rft1d.T2.sf0d( float(p.zc), p.df ) )
    assert 'pc-adj = adjusted critical p-value' in phi.table()


def test_refusals():
    y0, y1 = _two( seed=10 )
    spm = spm1d.stats.hotellings2( y0, y1 )
    with pytest.raises( SPM1DAttributeError, match='inference' ):
        spm.posthoc()
    phi = spm.inference( 0.05 ).posthoc()
    with pytest.raises( SPM1DAttributeError, match='has no attribute "inference"' ):
        phi.inference( 0.05 )                           # already inferred:  no such method
    with pytest.raises( SPM1DPostHocError ):
        phi.bonferroni( 0.05 )
    assert isinstance( SPM1DPostHocError(), SPM1DError )
    y, A = _groups( I=1, seed=11 )
    with pytest.raises( SPM1DError ):
        spm1d.stats.anova1( y[:, 0], A, cov_model='iid' ).inference( 0.05 ).posthoc().inference( 0.05, correction='t2' )
