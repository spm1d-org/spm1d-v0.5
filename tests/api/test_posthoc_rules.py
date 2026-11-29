'''
Rules for posthoc() arguments and results.
'''
import warnings
import numpy as np
import pytest
import spm1d
from spm1d import rng
from spm1d.exceptions import SPM1DError, SPM1DPostHocError, SPM1DKeywordError, SPM1DAttributeError, SPM1DUserWarning


def _anova1(Q=101, seed=0, k=3, mu=(0, 0, 3)):
    y, A = rng.anova1( nlevels=k, nsubj=8, Q=Q, fwhm=20, mu=list(mu), seed=seed )
    return y, A


def _two_level(proc):
    with warnings.catch_warnings():
        warnings.simplefilter( 'ignore', SPM1DUserWarning )
        if proc == 'anova1':
            y, A = rng.anova1( nlevels=2, nsubj=8, Q=101, fwhm=20, mu=[0, 3], seed=0 )
            return spm1d.stats.anova1( y, A, cov_model='iid' ).inference( 0.05 )
        if proc == 'anova1rm':
            y, A, S = rng.anova1rm( nlevels=2, nsubj=8, Q=101, fwhm=20, mu=[0, 3], seed=0 )
            return spm1d.stats.anova1rm( y, A, S, cov_model='iid' ).inference( 0.05 )
        if proc == 'manova1':
            rs = np.random.RandomState( 0 )
            Y  = np.concatenate( [rs.randn( 9, 3 ), rs.randn( 9, 3 ) + 3.0] );  A = np.repeat( [0, 1], 9 )
            return spm1d.stats.manova1( Y, A ).inference( 0.05 )
        if proc == 'ancova':
            rs = np.random.RandomState( 0 )
            A  = np.repeat( [0, 1], 10 );  x = rs.randn( 20 );  y = rs.randn( 20 ) + 2.0 * x + 4.0 * A
            return spm1d.stats.ancova( y, A, x, cov_model='iid' ).inference( 0.05 ), (y, A, x)
    raise ValueError( proc )


def test_an_uninferred_result_has_no_posthoc_and_points_at_inference():
    y, A = _anova1()
    F    = spm1d.stats.anova1( y, A, cov_model='iid' )
    with pytest.raises( SPM1DAttributeError, match='Did you mean "inference"' ) as e:
        F.posthoc()
    assert isinstance( e.value, AttributeError )
    assert not hasattr( F, 'posthoc' ) and hasattr( F.inference( 0.05 ), 'posthoc' )
    FF = spm1d.stats.anova2( y, A, np.tile( [0, 1], 12 ), cov_model='iid' )
    with pytest.raises( SPM1DAttributeError, match='Did you mean "inference"' ):
        FF.posthoc( 'A' )


def test_multi_factor_post_hoc_is_at_the_list_level_with_the_factor_first():
    yy, A, B = rng.anova2( nlevels=(3, 2), nsubj=6, Q=101, fwhm=20, mu=[[0, 0], [0, 0], [3, 3]], seed=1 )
    FFi = spm1d.stats.anova2( yy, A, B, cov_model='iid' ).inference( 0.05 )
    ph  = FFi.posthoc( 'A' )
    assert ph.factor == 'A' and ph.labels == ('A0 - A1', 'A0 - A2', 'A1 - A2')
    assert ph.omnibus is FFi['Main A'] and ph.alpha_omnibus == 0.05
    assert FFi.posthoc( factor='A' ).labels == ph.labels
    with pytest.raises( SPM1DPostHocError, match='needs a factor' ):
        FFi.posthoc()
    with pytest.raises( SPM1DError, match='one positional' ):
        FFi.posthoc( 'A', 'B' )
    with pytest.raises( SPM1DError, match='twice' ):
        FFi.posthoc( 'A', factor='B' )
    for item in ( FFi[0], FFi['Main B'], FFi['Interaction A:B'] ):
        with pytest.raises( SPM1DPostHocError, match='list level' ):
            item.posthoc()


def test_the_list_gates_on_the_chosen_factors_own_omnibus():
    yy, A, B = rng.anova2( nlevels=(3, 2), nsubj=6, Q=101, fwhm=20, mu=[[0, 0], [0, 0], [3, 3]], seed=1 )
    FFi = spm1d.stats.anova2( yy, A, B, cov_model='iid' ).inference( 0.05 )
    assert FFi['Main A'].h0reject and not FFi['Main B'].h0reject
    FFi.posthoc( 'A' )
    with pytest.raises( SPM1DPostHocError, match='failed to reach significance' ):
        FFi.posthoc( 'B' )


def test_the_subject_factor_is_refused_by_name():
    y, A, B, S = rng.anova2onerm( nlevels=(3, 3), nsubj=5, Q=101, fwhm=15, seed=2 )
    y  += (3.0 * A + 3.0 * B)[:, None]
    FFi = spm1d.stats.anova2onerm( y, A, B, S, cov_model='iid' ).inference( 0.05 )
    with pytest.raises( SPM1DPostHocError, match='subject factor' ):
        FFi.posthoc( 'SUBJ' )
    assert FFi.posthoc( 'B' ).labels == ('B0 - B1', 'B0 - B2', 'B1 - B2')
    y1, A1, S1 = rng.anova1rm( nlevels=3, nsubj=8, Q=101, fwhm=20, mu=[0, 0, 3], seed=0 )
    Fi = spm1d.stats.anova1rm( y1, A1, S1, cov_model='iid' ).inference( 0.05 )
    with pytest.raises( SPM1DPostHocError, match='only one factor' ):
        Fi.posthoc( factor='SUBJ' )


def test_a_one_way_design_refuses_factor():
    y, A = _anova1()
    Fi   = spm1d.stats.anova1( y, A, cov_model='iid' ).inference( 0.05 )
    with pytest.raises( SPM1DPostHocError, match='only one factor' ):
        Fi.posthoc( factor='A' )
    with pytest.raises( SPM1DError, match="Unknown correction 'A'" ):
        Fi.posthoc( 'A' )
    assert Fi.posthoc( 'bonf' ).labels == Fi.posthoc().labels
    assert float( Fi.posthoc( 'scheffe' )[0].zc ) == pytest.approx( float( Fi.posthoc( correction='scheffe' )[0].zc ) )
    with pytest.raises( SPM1DError, match='requires one argument' ):
        Fi.posthoc( 'bonf', 'scheffe' )
    with pytest.raises( SPM1DError, match='either posthoc\\("bonf"\\) or posthoc\\(correction="bonf"\\)' ):
        Fi.posthoc( 'bonf', correction='scheffe' )
    rs = np.random.RandomState( 0 )
    A3 = np.repeat( [0, 1, 2], 10 );  x = rs.randn( 30 );  y3 = rs.randn( 30 ) + 2.0 * x + 3.0 * (A3 == 2)
    Ci = spm1d.stats.ancova( y3, A3, x, cov_model='iid' ).inference( 0.05 )
    with pytest.raises( SPM1DPostHocError, match='only one factor' ):
        Ci.posthoc( factor='A' )
    Y  = rs.randn( 30, 3 ) + 2.0 * x[:, None] + 3.0 * (A3 == 1)[:, None]
    Mi = spm1d.stats.mancova( Y, A3, x ).inference( 0.05 )
    with pytest.raises( SPM1DPostHocError, match='only one factor' ):
        Mi.posthoc( factor='A' )


def test_comparisons_are_named_by_their_pair_label_and_print_it():
    y, A = _anova1()
    phi  = spm1d.stats.anova1( y, A, cov_model='iid' ).inference( 0.05 ).posthoc()
    assert [p.name for p in phi] == list( phi.labels ) == ['A0 - A1', 'A0 - A2', 'A1 - A2']
    assert [p._name_s for p in phi] == list( phi.labels )
    assert 'name    : A0 - A1' in repr( phi[0] )
    assert 'comparisons   :  [list of 3 comparisons]' in repr( phi )
    assert 'A0 - A2' not in repr( phi )
    Fi0  = spm1d.stats.anova1( y[:, 50], A, cov_model='iid' ).inference( 0.05 )
    assert 'name    : A0 - A1' in repr( Fi0.posthoc()[0] )
    FFi  = spm1d.stats.anova2( y, A, np.tile( [0, 1], 12 ), cov_model='iid' ).inference( 0.05 )
    assert FFi.posthoc( 'A' )[1].name == 'A0 - A2'


def test_a_comparison_is_terminal():
    y, A = _anova1()
    phi  = spm1d.stats.anova1( y, A, cov_model='iid' ).inference( 0.05 ).posthoc()
    for p in phi:
        assert p._teststat.terminal
        with pytest.raises( SPM1DPostHocError, match='no further post hoc comparisons' ):
            p.posthoc()
    phi0 = spm1d.stats.anova1( y[:, 50], A, cov_model='iid' ).inference( 0.05 ).posthoc()
    with pytest.raises( SPM1DPostHocError, match='no further post hoc comparisons' ):
        phi0[0].posthoc()


def test_multivariate_components_are_terminal_but_pairs_are_not():
    rs   = np.random.RandomState( 0 )
    y0   = rs.randn( 12, 3 );  y1 = rs.randn( 10, 3 ) + np.linspace( 1.5, 3.5, 3 )
    ph   = spm1d.stats.hotellings2( y0, y1 ).inference( 0.05 ).posthoc()
    assert [p.name for p in ph] == ['component 1', 'component 2', 'component 3']
    with pytest.raises( SPM1DPostHocError, match='no further post hoc comparisons' ):
        ph[0].posthoc()
    Y    = np.concatenate( [rs.randn( 9, 3 ) + 3.0 * g for g in range( 3 )] );  A = np.repeat( np.arange( 3 ), 9 )
    pm   = spm1d.stats.manova1( Y, A ).inference( 0.05 ).posthoc()
    assert pm[0].name == 'A0 - A1' and not getattr( pm[0]._teststat, 'terminal', False )
    sub  = pm[0].posthoc()                                   # the pair's components:  a further level
    assert [t.name for t in sub] == ['component 1', 'component 2', 'component 3']
    with pytest.raises( SPM1DPostHocError, match='no further post hoc comparisons' ):
        sub[0].posthoc()


def test_names_and_marks_survive_hdf5(tmp_path):
    y, A = _anova1()
    phi  = spm1d.stats.anova1( y, A, cov_model='iid' ).inference( 0.05 ).posthoc()
    spm1d.io.save( tmp_path / 'c.h5', phi[1] )
    back = spm1d.io.load( tmp_path / 'c.h5' )
    assert back.name == 'A0 - A2' and back._teststat.terminal
    with pytest.raises( SPM1DPostHocError, match='no further post hoc comparisons' ):
        back.posthoc()
    rs   = np.random.RandomState( 0 )
    Y    = np.concatenate( [rs.randn( 9, 3 ) + 3.0 * g for g in range( 3 )] );  A3 = np.repeat( np.arange( 3 ), 9 )
    pair = spm1d.stats.manova1( Y, A3 ).inference( 0.05 ).posthoc()[2]
    spm1d.io.save( tmp_path / 'p.h5', pair )
    back = spm1d.io.load( tmp_path / 'p.h5' )
    assert back.name == 'A1 - A2' and back._teststat.pair == ('A', 1, 2)
    assert [t.z for t in back.posthoc()] == pytest.approx( [t.z for t in pair.posthoc()] )


def test_the_correction_defaults_to_bonferroni_and_none_is_refused():
    y, A = _anova1()
    Fi   = spm1d.stats.anova1( y, A, cov_model='iid' ).inference( 0.05 )
    assert Fi.posthoc().correction == 'bonf'
    assert Fi.posthoc( correction='scheffe' ).correction == 'scheffe'
    with pytest.raises( SPM1DError, match='Unknown correction None' ):
        Fi.posthoc( correction=None )
    with pytest.raises( SPM1DError, match='Unknown correction' ):
        Fi.posthoc( correction='tukey' )


@pytest.mark.parametrize( 'kw', [dict(alpha=0.1), dict(method='perm'), dict(roi=None), dict(circular=True),
                                 dict(cluster_size=3), dict(withBonf=False), dict(dirn=1), dict(nperm=100),
                                 dict(zc=3.0), dict(_zc=3.0), dict(fwhm=10), dict(foo=1)] )
def test_no_inference_keyword_is_accepted(kw):
    y, A = _anova1()
    Fi   = spm1d.stats.anova1( y, A, cov_model='iid' ).inference( 0.05 )
    with pytest.raises( SPM1DKeywordError ):
        Fi.posthoc( **kw )
    rs   = np.random.RandomState( 0 )
    y0   = rs.randn( 12, 3 );  y1 = rs.randn( 10, 3 ) + np.linspace( 1.5, 3.5, 3 )
    Ti   = spm1d.stats.hotellings2( y0, y1 ).inference( 0.05 )
    with pytest.raises( SPM1DKeywordError ):
        Ti.posthoc( **kw )


def test_multivariate_posthoc_takes_no_correction():
    rs   = np.random.RandomState( 0 )
    y0   = rs.randn( 12, 3 );  y1 = rs.randn( 10, 3 ) + np.linspace( 1.5, 3.5, 3 )
    Ti   = spm1d.stats.hotellings2( y0, y1 ).inference( 0.05 )
    for v in ( 'bonf', 'scheffe', None ):
        with pytest.raises( SPM1DKeywordError, match='correction' ):
            Ti.posthoc( correction=v )
    Y    = rs.randn( 24, 3 );  A = np.repeat( [0, 1, 2], 8 );  B = np.tile( np.repeat( [0, 1], 4 ), 3 );  Y[A == 2] += 2.0
    FFi  = spm1d.stats.manova2( Y, A, B ).inference( 0.05 )
    with pytest.raises( SPM1DKeywordError, match='correction' ):
        FFi.posthoc( 'A', correction='bonf' )
    assert FFi.posthoc( 'A' ).labels == ('A0 - A1', 'A0 - A2', 'A1 - A2')


def test_the_comparisons_inherit_the_omnibus_inference_settings():
    y, A = _anova1()
    roi  = np.zeros( 101, bool );  roi[20:70] = True
    Fi   = spm1d.stats.anova1( y, A, cov_model='iid' ).inference( 0.05, roi=roi, circular=True, withBonf=False )
    phi  = Fi.posthoc()
    for p in phi:
        assert np.ma.is_masked( p.z ) and np.array_equal( np.ma.getmaskarray( p.z ), ~roi )
        assert p._iargs.kwargs['circular'] is True and p._iargs.kwargs['withBonf'] is False
        assert p.alpha == pytest.approx( 0.05 / 3 )
    phS  = Fi.posthoc( correction='scheffe' )
    assert all( np.ma.is_masked( p.z ) for p in phS )
    assert not any( np.ma.is_masked( p.z ) for p in spm1d.stats.anova1( y, A, cov_model='iid' ).inference( 0.05 ).posthoc() )
    rs   = np.random.RandomState( 0 )
    y0   = rs.randn( 10, 101, 3 );  y1 = rs.randn( 10, 101, 3 ) + 3.0
    Ti   = spm1d.stats.hotellings2( y0, y1 ).inference( 0.05, roi=roi )
    assert all( np.ma.is_masked( t.z ) for t in Ti.posthoc() )


def test_zc_is_not_a_user_option_of_inference():
    y, A = _anova1()
    F    = spm1d.stats.anova1( y, A, cov_model='iid' )
    with pytest.raises( SPM1DKeywordError ):
        F.inference( 0.05, zc=3.0 )
    with pytest.raises( SPM1DError ):
        F.inference( 0.05, method='rft', zc=3.0 )
    with pytest.raises( SPM1DError ):
        spm1d.stats.anova1( y[:, 50], A, cov_model='iid' ).inference( 0.05, zc=3.0 )


@pytest.mark.parametrize( 'proc, equivalent', [('anova1', 'ttest2'), ('anova1rm', 'ttest_paired'), ('manova1', 'hotellings2')] )
def test_a_two_level_one_way_design_names_its_equivalent(proc, equivalent):
    spmi = _two_level( proc )
    with pytest.raises( SPM1DPostHocError, match=equivalent ) as e:
        spmi.posthoc()
    assert 'for the signed comparison' in str( e.value )


def test_a_two_level_mancova_is_refused_without_another_route():
    rs = np.random.RandomState( 0 )
    A  = np.repeat( [0, 1], 10 );  x = rs.randn( 20 )
    Y  = rs.randn( 20, 3 ) + 2.0 * x[:, None] + 4.0 * A[:, None]
    Mi = spm1d.stats.mancova( Y, A, x ).inference( 0.05 )
    assert Mi.h0reject
    with pytest.raises( SPM1DPostHocError, match='repeat the mancova result itself' ) as e:
        Mi.posthoc()
    assert 'spm1d.stats.' not in str( e.value )


def test_a_two_level_ancova_names_the_glm_route():
    Ci, (y, A, x) = _two_level( 'ancova' )
    with pytest.raises( SPM1DPostHocError, match='glm' ) as e:
        Ci.posthoc()
    msg = str( e.value )
    assert 'A==0' in msg and 'A==1' in msg and 'c = np.array( [1, -1, 0] )' in msg
    X = np.array( [A == 0, A == 1, x], dtype=float ).T
    c = np.array( [1, -1, 0] )
    t = spm1d.stats.glm( y, X, c )
    assert float( t.z ) == pytest.approx( float( spm1d.stats.glm( y, Ci.design.X, np.array( [1, -1, 0] ) ).z ) )
    assert float( t.z )**2 == pytest.approx( float( Ci.z ) )


def test_a_two_level_factor_of_a_multi_factor_design_gives_a_one_item_list():
    yy, A, B = rng.anova2( nlevels=(3, 2), nsubj=6, Q=101, fwhm=20, mu=[[0, 3], [0, 3], [0, 3]], seed=1 )
    FFi = spm1d.stats.anova2( yy, A, B, cov_model='iid' ).inference( 0.05 )
    ph  = FFi.posthoc( 'B' )
    assert ph.ncomparisons == 1 and ph.labels == ('B0 - B1',)


def test_glm_and_formula_results_have_no_posthoc():
    y, A = _anova1()
    X    = np.array( [A == 0, A == 1, A == 2], dtype=float ).T
    gi   = spm1d.stats.glm( y, X, np.array( [1, -1, 0] ) ).inference( 0.05 )
    with pytest.raises( SPM1DPostHocError, match='spm1d.stats.glm' ):
        gi.posthoc()
    GGi  = spm1d.stats.glm( y, X, [np.array( [1, -1, 0] ), np.array( [0, 1, -1] )] ).inference( 0.05 )
    with pytest.raises( SPM1DPostHocError, match='spm1d.stats.glm' ):
        GGi.posthoc( 'A' )
    Fo   = spm1d.stats.formula( 'y ~ A', dict( y=y, A=A ), cov_model='iid' ).inference( 0.05 )
    with pytest.raises( SPM1DPostHocError, match='spm1d.stats.formula' ):
        Fo.posthoc()
    B    = np.tile( [0, 1], 12 )
    FFo  = spm1d.stats.formula( 'y ~ A * B', dict( y=y, A=A, B=B ), cov_model='iid' ).inference( 0.05 )
    with pytest.raises( SPM1DPostHocError, match='spm1d.stats.formula' ):
        FFo.posthoc( 'A' )
    with pytest.raises( SPM1DPostHocError, match='spm1d.stats.formula' ):
        FFo[0].posthoc()


@pytest.mark.parametrize( 'method', ['perm', 'fdr', 'bonf', 'uncorr'] )
def test_posthoc_follows_rft_and_param_inference_only(method):
    y, A = _anova1()
    F    = spm1d.stats.anova1( y, A, cov_model='iid' )
    kw   = dict( nperm=200 ) if method == 'perm' else {}
    with warnings.catch_warnings():
        warnings.simplefilter( 'ignore', SPM1DUserWarning )          # method="uncorr" warns on every call
        Fi = F.inference( 0.05, method=method, **kw )
    with pytest.raises( SPM1DPostHocError, match='method="%s"' % method ):
        Fi.posthoc()
    if method == 'perm':
        F0 = spm1d.stats.anova1( y[:, 50], A, cov_model='iid' )
        with pytest.raises( SPM1DPostHocError, match='method="perm"' ):
            F0.inference( 0.05, method='perm', nperm=200 ).posthoc()
    assert F.inference( 0.05 ).posthoc().ncomparisons == 3


def test_the_refusals_come_in_a_fixed_order():
    y, A = _anova1()
    with warnings.catch_warnings():
        warnings.simplefilter( 'ignore', SPM1DUserWarning )
        Fo = spm1d.stats.formula( 'y ~ A', dict( y=y[A < 2], A=A[A < 2] ), cov_model='iid' ).inference( 0.05 )
    with pytest.raises( SPM1DPostHocError, match='spm1d.stats.formula' ):
        Fo.posthoc( alpha=0.1 )
    Fp = spm1d.stats.anova1( y, A, cov_model='iid' ).inference( 0.05, method='perm', nperm=200 )
    with pytest.raises( SPM1DPostHocError, match='method="perm"' ):
        Fp.posthoc( alpha=0.1 )
    ph = spm1d.stats.anova1( y, A, cov_model='iid' ).inference( 0.05 ).posthoc()
    with pytest.raises( SPM1DPostHocError, match='no further post hoc comparisons' ):
        ph[0].posthoc( alpha=0.1 )
    T2 = _two_level( 'anova1' )
    with pytest.raises( SPM1DKeywordError, match='alpha' ):
        T2.posthoc( alpha=0.1 )
    with warnings.catch_warnings():
        warnings.simplefilter( 'ignore', SPM1DUserWarning )
        y2, A2 = rng.anova1( nlevels=2, nsubj=8, Q=101, fwhm=20, seed=0 )
        N2 = spm1d.stats.anova1( y2, A2, cov_model='iid' ).inference( 0.05 )
    assert not N2.h0reject
    with pytest.raises( SPM1DPostHocError, match='ttest2' ):
        N2.posthoc()
    y3, A3 = rng.anova1( nlevels=3, nsubj=8, Q=101, fwhm=20, seed=0 )
    N3 = spm1d.stats.anova1( y3, A3, cov_model='iid' ).inference( 0.05 )
    assert not N3.h0reject
    with pytest.raises( SPM1DPostHocError, match='failed to reach significance' ):
        N3.posthoc( factor='A' )
    with pytest.raises( SPM1DPostHocError, match='only one factor' ):
        spm1d.stats.anova1( y, A, cov_model='iid' ).inference( 0.05 ).posthoc( factor='A' )
    with warnings.catch_warnings():
        warnings.simplefilter( 'ignore', SPM1DUserWarning )
        yN, AN, BN = rng.anova2( nlevels=(3, 2), nsubj=6, Q=101, fwhm=20, seed=3 )
    NN = spm1d.stats.anova2( yN, AN, BN, cov_model='iid' ).inference( 0.05 )
    assert not any( f.h0reject for f in NN )
    with pytest.raises( SPM1DPostHocError, match='No effect of the "anova2" design reached significance' ):
        NN.posthoc( 'Z' )
    with pytest.raises( SPM1DPostHocError, match='No effect' ):
        NN.posthoc()
    yy, A2, B2 = rng.anova2( nlevels=(3, 2), nsubj=6, Q=101, fwhm=20, mu=[[0, 0], [0, 0], [3, 3]], seed=1 )
    GG = spm1d.stats.anova2( yy, A2, B2, cov_model='iid' ).inference( 0.05 )
    assert GG['Main A'].h0reject and not GG['Main B'].h0reject
    with pytest.raises( SPM1DPostHocError, match="Unknown factor 'Z'" ):
        GG.posthoc( 'Z' )
    with pytest.raises( SPM1DPostHocError, match='failed to reach significance' ):
        GG.posthoc( 'B' )
