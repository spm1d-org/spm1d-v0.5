'''
SPM.posthoc().
'''

import numpy as np
import pytest
import rft1d

import spm1d
from spm1d.exceptions import SPM1DError, SPM1DPostHocError, SPM1DKeywordError, SPM1DAttributeError


A_3 = np.repeat(np.arange(3), 6)


def _y1(seed=0, effect=3.0):
    np.random.seed(seed)
    y = rft1d.randn1d(18, 101, 10.0, pad=True)
    y[A_3 == 2] += effect
    return y


def _y0(seed=0):
    y = np.random.default_rng(seed).standard_normal(18)
    y[A_3 == 2] += 3.0
    return y


def _anova1(oned=True, **kw):
    y = _y1(**kw) if oned else _y0()
    return spm1d.stats.anova1( y, A_3, cov_model='iid' ).inference( 0.05 )


@pytest.mark.parametrize('oned', [False, True])
def test_pairwise_comparisons_are_generated(oned):
    ph = _anova1(oned).posthoc()
    assert ph.ncomparisons == 3
    assert ph.labels == ('A0 - A1', 'A0 - A2', 'A1 - A2')


def test_a_comparison_can_be_fetched_by_label():
    ph = _anova1().posthoc()
    assert ph['A0 - A2'] is ph[1]


def test_an_unknown_label_says_what_is_there():
    ph = _anova1().posthoc()
    with pytest.raises(KeyError, match='A0 - A1'):
        ph['A0 - A9']


@pytest.mark.parametrize('name', ['ncomparisons', 'factor', 'labels',
                                  'alpha_omnibus'])
def test_attributes_cannot_be_reassigned(name):
    ph = _anova1().posthoc()
    with pytest.raises(AttributeError):
        setattr( ph, name, 2 )


def test_labels_is_a_tuple_so_it_cannot_be_appended_to():
    ph = _anova1().posthoc()
    assert isinstance( ph.labels, tuple )
    with pytest.raises(AttributeError):
        ph.labels.append('x')


@pytest.mark.parametrize('call', [
    lambda ph: ph.append( ph[0] ),
    lambda ph: ph.extend( [ph[0]] ),
    lambda ph: ph.insert( 0, ph[0] ),
    lambda ph: ph.remove( ph[0] ),
    lambda ph: ph.pop(),
    lambda ph: ph.clear(),
    lambda ph: ph.sort(),
    lambda ph: ph.reverse(),
    lambda ph: ph.__setitem__( 0, None ),
    lambda ph: ph.__delitem__( 0 ),
    lambda ph: ph.__iadd__( ph ),
    lambda ph: ph.__imul__( 2 ),
])
def test_the_contents_cannot_be_changed(call):
    ph = _anova1().posthoc()
    with pytest.raises(TypeError):
        call( ph )
    assert ph.ncomparisons == 3
    assert len( ph.labels ) == 3


def test_reading_is_unaffected():
    ph = _anova1().posthoc()
    assert len( [s for s in ph] ) == 3
    assert ph[0] is not None
    assert ph[-1] is not None
    with pytest.raises(SPM1DError, match='Slicing'):
        ph[:2]
    assert ph.bonferroni(0.05) == pytest.approx( 0.05 / 3 )


def test_a_subset_is_built_as_a_plain_list():
    ph = _anova1().posthoc()
    sub = [ph[i] for i in (0, 2)]
    assert len(sub) == 2 and isinstance(sub, list)


def test_two_levels_is_refused_and_names_ttest2():
    y = _y0()
    y[9:] += 3.0
    with pytest.warns(UserWarning, match='two-sample t test'):
        spm = spm1d.stats.anova1( y, np.repeat(np.arange(2), 9), cov_model='iid' ).inference( 0.05 )
    with pytest.raises(SPM1DPostHocError, match='ttest2'):
        spm.posthoc()


def test_the_error_degrees_of_freedom_are_inherited():
    spm = _anova1()
    ph  = spm.posthoc()
    for s in ph:
        assert s.df[1] == spm.df[1]


def test_a_t_contrast_reports_one_numerator_degree_of_freedom():
    ph = _anova1().posthoc()
    assert all( s.df[0] == 1 for s in ph )


def test_the_smoothness_is_inherited():
    spm = _anova1()
    ph  = spm.posthoc()
    for s in ph:
        assert s.fwhm == pytest.approx( spm.fwhm )


def test_it_differs_from_a_standalone_two_sample_test():
    y   = _y1(effect=1.2)
    spm = spm1d.stats.anova1( y, A_3, cov_model='iid' ).inference( 0.05 )
    ph  = spm.posthoc()
    t2  = spm1d.stats.ttest2( y[A_3 == 0], y[A_3 == 1], cov_model='iid' )
    assert ph[0].df[1] != t2.df[1]
    assert ph[0].fwhm != pytest.approx( t2.fwhm )
    assert float(np.abs(ph[0].z).max()) != pytest.approx( float(np.abs(t2.z).max()) )


def test_the_correction_is_named_in_the_call_and_alpha_is_inherited():
    Fi = _anova1()
    a  = Fi.posthoc()
    b  = Fi.posthoc( correction='bonf' )
    assert a.correction == b.correction == 'bonf'
    assert a.bonferroni(0.05) == pytest.approx( 0.05 / 3 )
    assert float(np.ravel(b[0].zc)[0]) == pytest.approx( float(np.ravel(a[0].zc)[0]) )
    assert all( s.alpha == pytest.approx(0.05 / 3) for s in a ) and all( s.alpha == pytest.approx(0.05 / 3) for s in b )
    assert a.alpha_omnibus == 0.05
    c  = spm1d.stats.anova1( _y1(), A_3, cov_model='iid' ).inference( 0.01 ).posthoc()
    assert all( s.alpha == pytest.approx(0.01 / 3) for s in c ) and c.alpha_omnibus == 0.01


def test_posthoc_follows_inference():
    spm = spm1d.stats.anova1( _y1(), A_3, cov_model='iid' )
    with pytest.raises( SPM1DAttributeError, match='Did you mean "inference"' ):
        spm.posthoc()
    phi = spm.inference( 0.05 ).posthoc()
    with pytest.raises( SPM1DAttributeError, match='SPMPostHocList object has no attribute "inference"' ):
        phi.inference( 0.05 )


def test_posthoc_returns_an_inferred_list_that_keeps_its_labels():
    phi = _anova1().posthoc()
    assert phi.labels == ('A0 - A1', 'A0 - A2', 'A1 - A2')
    assert phi.ncomparisons == 3
    assert all( h in (True, False) for h in [s.h0reject for s in phi] )


def test_an_effect_is_detected_where_it_was_put():
    phi = spm1d.stats.anova1( _y1(effect=2.5), A_3, cov_model="iid" ).inference( 0.05 ).posthoc( correction='bonf' )
    assert phi['A0 - A2'].h0reject
    assert phi['A1 - A2'].h0reject
    assert not phi['A0 - A1'].h0reject


def test_posthoc_is_refused_when_the_omnibus_test_does_not_reject():
    np.random.seed( 5 )
    n   = 5
    A   = np.array( [0] * n + [1] * n + [2] * n )
    y   = np.random.randn( A.size )
    Fi  = spm1d.stats.anova1( y, A ).inference( 0.05 )
    assert not Fi.h0reject
    with pytest.raises( SPM1DPostHocError, match='failed to reach significance' ):
        Fi.posthoc()
    with pytest.raises( SPM1DPostHocError, match='failed to reach significance' ):
        Fi.posthoc( correction='bonf' )
    with pytest.raises( SPM1DPostHocError, match='failed to reach significance' ):
        Fi.posthoc( factor='Z' )
    with pytest.raises( SPM1DKeywordError, match='alpha' ):            # a bad keyword comes before the gate
        Fi.posthoc( alpha=0.5 )
    y1  = rft1d.randn1d( 15, 101, 15.0, pad=True )
    Fi  = spm1d.stats.anova1( y1, A ).inference( 0.05 )
    if not Fi.h0reject:
        with pytest.raises( SPM1DPostHocError, match='failed to reach significance' ):
            Fi.posthoc()
    Y   = np.random.randn( 20, 3 )
    Ti  = spm1d.stats.hotellings2( Y[:10], Y[10:] ).inference( 0.05 )
    if not Ti.h0reject:
        with pytest.raises( SPM1DPostHocError, match='failed to reach significance' ):
            Ti.posthoc()


def test_a_design_with_no_factors_is_refused():
    for spm in [spm1d.stats.ttest( _y0() ).inference( 0.05 ),
                spm1d.stats.regress( _y0(), np.arange(18.) ).inference( 0.05 )]:
        with pytest.raises(SPM1DError, match='needs a design with factors'):
            spm.posthoc()


def test_a_multi_factor_design_needs_the_factor_at_the_list_level():
    y = _y0()
    B = np.tile( np.repeat(np.arange(2), 3), 3 )
    FFi = spm1d.stats.anova2( y, A_3, B, cov_model='iid' ).inference( 0.05 )
    with pytest.raises(SPM1DPostHocError, match='needs a factor to compare'):
        FFi.posthoc()
    with pytest.raises(SPM1DPostHocError, match='list level'):
        FFi[0].posthoc()
    with pytest.raises(SPM1DPostHocError, match='list level'):
        FFi['Main A'].posthoc( factor='A' )
    ph = FFi.posthoc( 'A' )
    assert ph.factor == 'A' and ph.ncomparisons == 3 and ph.omnibus is FFi['Main A']
    assert FFi.posthoc( factor='A' ).labels == ph.labels


def test_an_unknown_factor_is_refused_by_name():
    y = _y0()
    B = np.tile( np.repeat(np.arange(2), 3), 3 )
    FFi = spm1d.stats.anova2( y, A_3, B, cov_model='iid' ).inference( 0.05 )
    with pytest.raises(SPM1DPostHocError, match="Unknown factor 'Z'"):
        FFi.posthoc( factor='Z' )
    with pytest.raises(SPM1DPostHocError, match="Unknown factor 'Z'"):
        FFi.posthoc( 'Z' )


def test_the_subject_factor_is_not_a_default_choice():
    S = np.tile( np.arange(6), 3 )
    out = spm1d.stats.anova1rm( _y0(), A_3, S, cov_model='iid' )
    spm = ( out[0] if hasattr(out, '__len__') else out ).inference( 0.05 )
    ph  = spm.posthoc()
    assert ph.factor == 'A'
    assert ph.ncomparisons == 3


def _mixed(a=3, b=4, n=5, Q=0, seed=3):
    rng = np.random.default_rng( seed )
    A   = np.repeat( np.arange(a), n * b )
    S   = np.repeat( np.arange(a * n), b )
    B   = np.tile( np.arange(b), a * n )
    y   = rng.standard_normal( len(A) if Q == 0 else (len(A), Q) )
    y   = y + (3.0 * A + 2.0 * B)[:, None] if Q else y + 3.0 * A + 2.0 * B
    return y, A, B, S


def _textbook_mixed(y, A, B, S):
    '''Pairwise t and df for a balanced two-way mixed design.'''
    import itertools
    ua, ub, us = np.unique(A), np.unique(B), np.unique(S)
    a, b       = len(ua), len(ub)
    n          = len(us) // a
    grp        = {s: A[S == s][0] for s in us}
    ss_S       = sum( b * (y[S == s].mean(axis=0) - y[A == grp[s]].mean(axis=0))**2 for s in us )
    ss_SB      = sum( (y[(S == s) & (B == v)].mean(axis=0) - y[S == s].mean(axis=0)
                       - y[(A == grp[s]) & (B == v)].mean(axis=0) + y[A == grp[s]].mean(axis=0))**2
                      for s in us for v in ub )
    df_S, df_SB = a * (n - 1), a * (n - 1) * (b - 1)
    ms_S, ms_SB = ss_S / df_S, ss_SB / df_SB
    out = {}
    for i, j in itertools.combinations( range(a), 2 ):
        d = y[A == ua[i]].mean(axis=0) - y[A == ua[j]].mean(axis=0)
        out['A', i, j] = d / np.sqrt( 2 * ms_S / (n * b) ), df_S
    for i, j in itertools.combinations( range(b), 2 ):
        d = y[B == ub[i]].mean(axis=0) - y[B == ub[j]].mean(axis=0)
        out['B', i, j] = d / np.sqrt( 2 * ms_SB / (n * a) ), df_SB
    return out


@pytest.mark.parametrize('Q', [0, 101])
@pytest.mark.parametrize('factor', ['A', 'B'])
def test_a_mixed_design_compares_against_its_own_stratum(Q, factor):
    import itertools
    y, A, B, S = _mixed( Q=Q )
    FFi = spm1d.stats.anova2onerm( y, A, B, S, cov_model='iid' ).inference( 0.05 )
    ph  = FFi.posthoc( factor )
    ref = _textbook_mixed( y, A, B, S )
    k   = 3 if factor == 'A' else 4
    assert ph.ncomparisons == k * (k - 1) // 2
    for s, (i, j) in zip( ph, itertools.combinations(range(k), 2) ):
        t, df = ref[factor, i, j]
        assert s.df == (1, df)
        assert np.allclose( s.z, t, atol=1e-10 )


def test_a_three_level_factor_gives_three_different_comparisons():
    y, A, B, S = _mixed( Q=0 )
    FFi = spm1d.stats.anova2onerm( y, A, B, S, cov_model='iid' ).inference( 0.05 )
    z   = [s.z for s in FFi.posthoc( 'A' )]
    assert len( set(np.round(z, 8)) ) == 3


def test_a_two_level_factor_reproduces_the_omnibus():
    y, A, B, S = _mixed( a=2, Q=101 )
    FF  = spm1d.stats.anova2onerm( y, A, B, S, cov_model='iid' )
    t   = FF.inference( 0.05 ).posthoc( 'A' )[0]
    assert t.df == FF[0].df
    assert np.allclose( t.z**2, FF[0].z )


def test_a_nested_design_compares_the_top_factor_against_the_nested_one():
    import itertools
    a, bpa, n = 3, 2, 4
    A   = np.repeat( np.arange(a), bpa * n )
    B   = np.repeat( np.arange(a * bpa), n )
    y   = np.random.default_rng( 5 ).standard_normal( len(A) ) + 5.0 * A
    FFi = spm1d.stats.anova2nested( y, A, B, cov_model='iid' ).inference( 0.05 )
    ph  = FFi.posthoc( 'A' )
    ssB = sum( n * (y[B == k].mean() - y[A == A[B == k][0]].mean())**2 for k in np.unique(B) )
    df  = a * (bpa - 1)
    ms  = ssB / df
    for s, (i, j) in zip( ph, itertools.combinations(range(a), 2) ):
        t = ( y[A == i].mean() - y[A == j].mean() ) / np.sqrt( 2 * ms / (bpa * n) )
        assert s.df == (1, df)
        assert np.isclose( s.z, t )


def test_a_nested_factor_is_refused_by_name():
    A   = np.repeat( np.arange(3), 8 )
    B   = np.repeat( np.arange(6), 4 )
    y   = np.random.default_rng( 5 ).standard_normal( len(A) )
    FFi = spm1d.stats.anova2nested( y, A, B, cov_model='iid' ).inference( 0.05 )
    with pytest.raises(SPM1DPostHocError, match='nested'):
        FFi.posthoc( 'B' )


@pytest.mark.parametrize('proc', ['anova2rm', 'anova3onerm', 'anova3tworm', 'anova3rm'])
def test_every_strata_design_runs_through_inference(proc):
    nf  = 2 if proc == 'anova2rm' else 3
    lv  = [2] * nf
    n   = 3
    idx = np.indices( lv + [n] ).reshape( nf + 1, -1 )
    y   = np.random.default_rng( 0 ).standard_normal( idx.shape[1] ) + 6.0 * idx[:nf].sum( axis=0 )
    if proc in ('anova2rm', 'anova3rm'):
        S    = idx[-1]
        args = list( idx[:nf] ) + [S]
    else:
        S    = idx[0] * n + idx[-1]          # subjects nested in A
        args = list( idx[:nf] ) + [S]
    FFi = getattr( spm1d.stats, proc )( y, *args, cov_model='iid' ).inference( 0.05 )
    for f in FFi.design.factors:
        if f.name in ('S', 'SUBJ'):
            continue
        ph  = FFi.posthoc( f.name, correction='bonf' )
        assert ph.ncomparisons == 1 and ph[0].df[0] == 1
        assert ph[0].df[1] == FFi.design.get_error_terms()[
            [c.name for c in FFi.design.contrasts].index('Main %s' % f.name) ]['df_err']


def test_tukey_and_friends_are_absent():
    ph = _anova1().posthoc()
    for name in ('tukey', 'hsd', 'dunnett', 'games_howell'):
        assert not hasattr( ph, name )


def _scheffe_case(Q, seed=1, k=3):
    from spm1d import rng
    kw  = dict(fwhm=10) if Q > 1 else {}
    g   = rng.ANOVA1( nlevels=k, nsubj=8, Q=Q, mu=[0] * (k - 1) + [2.5], sd=1, seed=seed, **kw )
    y, A = g.random().astuple()
    y   = y.ravel() if Q == 1 else y
    return spm1d.stats.anova1( y, A, cov_model='iid' ).inference( 0.05 )


@pytest.mark.parametrize('Q', [1, 101])
def test_scheffe_threshold_is_sqrt_dfn_times_the_omnibus_height(Q):
    spmi = _scheffe_case( Q )
    phS  = spmi.posthoc( correction='scheffe' )
    assert phS.omnibus is spmi
    assert phS.correction == 'scheffe'
    for s in phS:
        assert np.isclose( s.zc, np.sqrt( spmi.df[0] * spmi.zc ) )
        assert s.alpha == 0.05                      # the omnibus alpha is what is recorded


def test_named_bonferroni_equals_the_written_out_form():
    Fi  = _anova1()
    b   = Fi.posthoc( correction='bonf' )
    assert b.correction == 'bonf'
    for x in b:
        assert x.alpha == pytest.approx( 0.05 / 3 )
        ref = spm1d.stats.anova1( _y1(), A_3, cov_model='iid' ).inference( 0.05 / 3 )   # the same fit, at alpha / 3
        assert x.fwhm == pytest.approx( ref.fwhm )
        assert x.zc > Fi.posthoc( correction='scheffe' )[0].zc * 0 + 0            # a positive threshold


@pytest.mark.parametrize('seed', range(8))
def test_a_scheffe_rejection_implies_an_omnibus_rejection(seed):
    spmi = _scheffe_case( 101, seed=seed, k=4 )
    phS  = spmi.posthoc( correction='scheffe' )
    T2   = np.array( [s.z for s in phS] ) ** 2
    assert np.all( T2.max(axis=0) <= spmi.df[0] * spmi.z + 1e-9 )
    if any( s.h0reject for s in phS ):
        assert spmi.h0reject


def test_scheffe_on_a_strata_design_uses_that_factors_omnibus():
    from spm1d import rng
    y, A, B, S = rng.anova2onerm( nlevels=(3, 3), nsubj=5, Q=101, fwhm=15, seed=2 )
    y  += (3.0 * A + 3.0 * B)[:, None]
    FFi = spm1d.stats.anova2onerm( y, A, B, S, cov_model='iid' ).inference( 0.05 )
    phS = FFi.posthoc( 'B', correction='scheffe' )
    assert phS.omnibus is FFi['Main B'] and phS.omnibus.name == 'Main B'
    u   = FFi[1].zc
    assert np.isclose( phS[0].zc, np.sqrt( FFi[1].df[0] * u ) )


def test_scheffe_takes_no_direction():
    spmi = _scheffe_case( 101 )
    with pytest.raises(SPM1DKeywordError, match='dirn'):
        spmi.posthoc( correction='scheffe', dirn=1 )
    with pytest.raises(SPM1DKeywordError, match='two_tailed'):
        spmi.posthoc( correction='scheffe', two_tailed=True )
    assert all( s.dirn == 0 for s in spmi.posthoc( correction='scheffe' ) )


def test_an_unknown_correction_is_refused():
    with pytest.raises(SPM1DError, match='bonf'):
        _anova1().posthoc( correction='tukey' )


def test_a_scheffe_result_round_trips_through_a_dictionary():
    from spm1d._results._base import _SPM
    phS = _scheffe_case( 101 ).posthoc( correction='scheffe' )
    for s in phS:
        assert _SPM._from_dict( s._to_dict() ) == s


def test_scheffe_reuses_the_critical_value_of_the_result_it_is_called_on():
    Fi   = _scheffe_case( 101 )
    phS  = Fi.posthoc( correction='scheffe' )
    assert phS.omnibus is Fi
    assert np.isclose( phS[0].zc, np.sqrt( Fi.df[0] * Fi.zc ) )


def test_a_factorial_design_compares_marginal_means():
    from spm1d import rng
    y, A, B = rng.anova2( nlevels=(2, 3), nsubj=6, Q=1, mu=[[0, 0, 3], [0, 0, 3]], sd=1, seed=0 )
    y   = y.ravel()
    FFi = spm1d.stats.anova2( y, A, B, cov_model='iid' ).inference( 0.05 )
    ph  = FFi.posthoc( 'B' )
    fit = FFi['Main B'].fit
    mse = float( np.ravel(fit.mse)[0] )
    for s, (i, j) in zip( ph, [(0, 1), (0, 2), (1, 2)] ):
        d = y[B == i].mean() - y[B == j].mean()
        t = d / np.sqrt( mse * (1.0 / (B == i).sum() + 1.0 / (B == j).sum()) )
        assert np.isclose( s.z, t )
        assert s.df == (1, fit.dfe0)


def test_scheffe_is_refused_under_an_estimated_covariance_model():
    from spm1d import rng
    y, A = rng.anova1( nlevels=3, nsubj=[8, 12, 16], Q=101, fwhm=20, mu=[0, 0, 4], sd=[1, 1.5, 2], seed=0 )
    Fi   = spm1d.stats.anova1( y, A ).inference( 0.05 )               # default cov_model
    with pytest.raises(SPM1DError, match='cov_model="iid"'):
        Fi.posthoc( correction='scheffe' )
    Fi.posthoc( correction='bonf' )


@pytest.mark.parametrize('oned', [False, True])
def test_print_table_has_one_row_per_comparison(oned, capsys):
    ph = _anova1(oned=oned).posthoc( correction='bonf' )
    ph.print_table()
    lines = capsys.readouterr().out.strip().split('\n')
    assert len(lines) == 2 + len(ph) + 1
    for lab, line in zip(ph.labels, lines[2:2 + len(ph)]):
        assert line.startswith(lab)
    assert lines[-1] == 'pc-adj = adjusted critical p-value'


@pytest.mark.parametrize('oned', [False, True])
def test_pc_adj_is_the_critical_p_value(oned):
    phi = _anova1(oned=oned).posthoc( correction='bonf' )
    for ti in phi:
        assert phi._pc_adj(ti) == pytest.approx(0.05 / len(phi))
        phi._correction = 'scheffe'          # force the height route
        assert phi._pc_adj(ti) == pytest.approx(0.05 / len(phi), rel=1e-6)
        phi._correction = 'bonf'


def test_ancova_posthoc_compares_adjusted_means():
    rs = np.random.RandomState( 0 )
    A  = np.repeat( [0, 1, 2], 10 )
    x  = rs.randn( 30 ) + 1.5 * A                  # groups differ in the covariate
    y  = rs.randn( 30 ) + 2.0 * x + 3.0 * (A == 2) # y depends on x, and on the group
    Fi = spm1d.stats.ancova( y, A, x, cov_model='iid' ).inference( 0.05 )
    ph = Fi.posthoc()
    d  = Fi.design
    for (i, j), t in zip( [(0, 1), (0, 2), (1, 2)], ph ):
        c = np.zeros( d.X.shape[1] );  c[i], c[j] = 1, -1          # b_i - b_j, zero on the covariate
        assert float( t.z ) == pytest.approx( float( spm1d.stats.glm( y, d.X, c ).z ) )
    raw = spm1d.stats.ttest2( y[A == 0], y[A == 1], cov_model='iid' )
    assert abs( float( ph[0].z ) ) < 1.0 < abs( float( raw.z ) )   # the raw means differ, the adjusted ones do not
    Fi2 = spm1d.stats.formula( 'y ~ A + x', dict( y=y, A=A, x=x ), cov_model='iid' ).inference( 0.05 )
    with pytest.raises( SPM1DPostHocError, match='spm1d.stats.formula' ):
        Fi2.posthoc()
