'''
Two- and three-way MANOVA, one-way MANCOVA and multivariate formulas.
'''
import numpy as np
import pytest
import spm1d
from spm1d.exceptions import SPM1DError, SPM1DPostHocError


def _data():
    rs = np.random.RandomState( 7 )
    A  = np.repeat( [0, 1], 12 )
    B  = np.tile( np.repeat( [0, 1, 2], 4 ), 2 )
    Y  = rs.randn( 24, 3 );  Y[A == 1, 0] += 1.0;  Y[B == 2, 1] += 0.8
    x  = rs.randn( 24 )
    G  = np.tile( [0, 1], 12 )
    return Y, A, B, x, G


def _wilks(FF):
    return [ float( f.fit.wilks ) for f in FF ]


def _f(FF):
    return [ float( f.z ) for f in FF ]


def _df(FF):
    return [ ( int(f.df[0]), float(f.df[1]) ) for f in FF ]


def test_manova2_matches_statsmodels_balanced():
    Y, A, B, x, G = _data()
    FF = spm1d.stats.manova2( Y, A, B )
    assert FF.effect_labels == ('Main A', 'Main B', 'Interaction A:B')
    assert all( f.STAT == 'F' for f in FF )
    assert _wilks( FF ) == pytest.approx( [0.6290509583075362, 0.655831645639654, 0.773781368782632], rel=1e-12 )
    assert _f( FF )  == pytest.approx( [3.1450470950, 1.2523757693, 0.7296949431], rel=1e-9 )
    assert _df( FF ) == [ (3, 16.0), (6, 32.0), (6, 32.0) ]
    assert [ float(f.p) for f in FF.inference(0.05) ] == pytest.approx( [0.0542208, 0.306681, 0.629136], rel=1e-5 )


def test_manova2_matches_statsmodels_unbalanced():
    Y, A, B, x, G = _data()
    idx = np.r_[0:24][ np.r_[0:24] != 5 ]
    FF  = spm1d.stats.manova2( Y[idx], A[idx], B[idx] )
    assert _wilks( FF ) == pytest.approx( [0.6637009287709386, 0.5562777848916671, 0.7464466307557283], rel=1e-12 )


def test_manova3_matches_statsmodels():
    Y, A, B, x, G = _data()
    FF = spm1d.stats.manova3( Y, A, B, G )
    assert len( FF ) == 7
    assert _wilks( FF ) == pytest.approx( [0.45658126430778, 0.6398312449720376, 0.8112598654785653,
                                           0.7495765896761445, 0.7313102628815998, 0.8244271015129989,
                                           0.6319613094978409], rel=1e-12 )
    assert _f( FF )  == pytest.approx( [3.9673020495, 0.8338827748, 0.7755021646, 0.5167553929,
                                        1.2246955944, 0.3378207710, 0.8597500624], rel=1e-9 )
    assert _df( FF ) == [ (3, 10.0), (6, 20.0), (3, 10.0), (6, 20.0), (3, 10.0), (6, 20.0), (6, 20.0) ]


def test_mancova_matches_statsmodels():
    Y, A, B, x, G = _data()
    F  = spm1d.stats.mancova( Y, A, x )
    assert not isinstance( F, list ) and F.name == 'Main A'
    assert _wilks( [F] ) == pytest.approx( [0.6391267000936591], rel=1e-12 )
    assert _f( [F] )  == pytest.approx( [3.5760216231], rel=1e-9 )
    assert _df( [F] ) == [ (3, 19.0) ]
    F2 = spm1d.stats.mancova( Y, A, np.column_stack( [x, x**2] ) )
    assert float( F2.fit.wilks ) != pytest.approx( float( F.fit.wilks ) )


def test_formula_matches_statsmodels_and_the_named_forms():
    Y, A, B, x, G = _data()
    data = dict( Y=Y, A=A, B=B, x=x )
    FF   = spm1d.stats.formula( 'Y ~ A * B + x', data, multivariate=True )
    lab  = dict( zip( FF.effect_labels, _wilks( FF ) ) )
    assert lab['Main A']          == pytest.approx( 0.6077314307800581, rel=1e-12 )
    assert lab['Main B']          == pytest.approx( 0.6351200090065108, rel=1e-12 )
    assert lab['Interaction A:B'] == pytest.approx( 0.6565619829978047, rel=1e-12 )
    assert lab['x']               == pytest.approx( 0.8015038297878421, rel=1e-12 )
    a = spm1d.stats.manova2( Y, A, B );  b = spm1d.stats.formula( 'Y ~ A * B', data, multivariate=True )
    assert _wilks( a ) == pytest.approx( _wilks( b ) )
    a = spm1d.stats.mancova( Y, A, x );  b = spm1d.stats.formula( 'Y ~ A + x', data, multivariate=True )
    assert float( a.fit.wilks ) == pytest.approx( _wilks( b )[0] )
    c = spm1d.stats.cca( Y, x );         b = spm1d.stats.formula( 'Y ~ x', data, multivariate=True )
    assert float( c.z ) == pytest.approx( float( b.z ) )


def test_a_3d_response_is_multivariate_without_being_told():
    Y, A, B, x, G = _data()
    rs = np.random.RandomState( 1 )
    Y1 = rs.randn( 24, 41, 3 );  Y1[A == 1, :, 0] += 1.5
    FF = spm1d.stats.formula( 'Y ~ A * B', dict( Y=Y1, A=A, B=B ) )
    assert all( f.STAT == 'F' and f.dim == 1 for f in FF )
    a  = spm1d.stats.manova2( Y1, A, B )
    for f, g in zip( FF, a ):
        assert np.allclose( f.z, g.z )
    FFi = FF.inference( 0.05 )
    assert FFi['Main A'].h0reject


def test_refusals():
    Y, A, B, x, G = _data()
    with pytest.raises( SPM1DError ):
        spm1d.stats.manova2( Y, A, B, cov_model='unstructured' )
    with pytest.raises( SPM1DError ):            # a subject variable:  no repeated-measures MANOVA
        spm1d.stats.formula( 'Y ~ A', dict( Y=Y, A=A, S=np.tile( np.arange(12), 2 ) ), subject='S', multivariate=True )
    with pytest.raises( SPM1DError, match='covariates for' ):   # a covariate field
        spm1d.stats.mancova( np.random.RandomState(0).randn( 8, 100, 3 ), np.repeat([0,1],4), np.random.RandomState(1).randn( 8, 100 ) )


@pytest.mark.parametrize( 'Q', [None, 41] )
def test_posthoc_pairs_then_components(Q):
    rs  = np.random.RandomState( 2 )
    A   = np.repeat( [0, 1, 2], 8 );  B = np.tile( np.repeat( [0, 1], 4 ), 3 )
    shp = (24, Q, 3) if Q else (24, 3)
    Y   = rs.randn( *shp );  Y[A == 2] += 2.0
    FFi = spm1d.stats.manova2( Y, A, B ).inference( 0.05 )
    ph  = FFi.posthoc( 'A' )
    assert ph.labels == ('A0 - A1', 'A0 - A2', 'A1 - A2')
    assert ph.omnibus is FFi['Main A']
    r    = FFi['Main A'].fit._r
    lam1 = np.asarray( r['lam'] )[..., 0]
    for p in ph:
        assert p.STAT == 'T2' and tuple( p.df ) == ( 3, r['df_e'] )
        assert np.all( np.asarray(p.z) <= r['df_e'] * lam1 * (1 + 1e-10) )      # a pair cannot exceed Roy's root
        over = np.asarray( p.z ) > p.zc
        assert np.all( np.asarray( FFi['Main A'].z )[over] > FFi['Main A'].zc )   # coherent with Wilks
    assert ph['A0 - A2'].h0reject or ph['A1 - A2'].h0reject
    sub = ph['A0 - A2'].posthoc()                   # the pair's components, pooled over all cells
    assert len( sub ) == 3 and sub.zc == pytest.approx( ph.zc )
    for t in sub:
        assert tuple( t.df ) == ( 1, r['df_e'] )
        assert np.all( np.asarray(t.z)**2 <= np.asarray( ph['A0 - A2'].z ) * (1 + 1e-10) )
    assert np.all( np.asarray( sub.loadings ).sum( axis=-1 ) < 0 )              # A0 - A2 < 0
    from spm1d.exceptions import SPM1DPostHocError
    if FFi['Main B'].h0reject:
        phB = FFi.posthoc( 'B' )
        assert phB.labels == ('B0 - B1',) and phB.omnibus is FFi['Main B']
    else:
        with pytest.raises( SPM1DPostHocError, match='significance' ):
            FFi.posthoc( 'B' )
    with pytest.raises( SPM1DPostHocError, match='list level' ):       # items of a multi-factor list refuse
        FFi['Main A'].posthoc()
    with pytest.raises( SPM1DPostHocError ):
        FFi['Interaction A:B'].posthoc()


def test_manova1_posthoc_unchanged():
    rs = np.random.RandomState( 3 )
    A  = np.repeat( [0, 1, 2], 9 );  Y = rs.randn( 27, 3 );  Y[A == 2] += 1.5
    ph = spm1d.stats.manova1( Y, A ).inference( 0.05 ).posthoc()
    assert ph.labels == ('A0 - A1', 'A0 - A2', 'A1 - A2')
    sub = ph[1].posthoc()
    for i, t in enumerate( sub ):
        ref = spm1d.stats.anova1( Y[:, i], A, cov_model='iid' ).inference( 0.05 ).posthoc()[1]
        assert float( t.z ) == pytest.approx( float( ref.z ) )


def test_mancova_posthoc_compares_adjusted_means():
    rs = np.random.RandomState( 0 )
    A  = np.repeat( [0, 1, 2], 10 )
    x  = rs.randn( 30 ) + 1.5 * A
    Y  = rs.randn( 30, 3 ) + 2.0 * x[:, None] + 3.0 * (A == 1)[:, None]    # a group effect:  posthoc() needs a rejected omnibus test
    ph = spm1d.stats.mancova( Y, A, x ).inference( 0.05 ).posthoc()
    from spm1d.stats._mv._mvfit import run_glm
    d  = ph[0].design
    c  = np.zeros( d.X.shape[1] );  c[0], c[1] = 1, -1
    assert float( ph[0].z ) == pytest.approx( float( run_glm( d, Y, c, stat='T2' ).z ) )
    assert float( ph[0].z ) != pytest.approx( float( spm1d.stats.hotellings2( Y[A == 0], Y[A == 1] ).z ), rel=1e-3 )
    sub = ph[0].posthoc()
    for i, t in enumerate( sub ):
        ref = spm1d.stats.ancova( Y[:, i], A, x, cov_model='iid' ).inference( 0.05 ).posthoc()[0]
        assert float( t.z ) == pytest.approx( float( ref.z ) )
