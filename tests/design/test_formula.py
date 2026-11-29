'''
Model formulas.
'''

import warnings
import numpy as np
import pytest

pytest.importorskip( 'formulaic' )

import spm1d
from spm1d.exceptions import SPM1DError, SPM1DKeywordError
from spm1d import rng, stats
from spm1d.exceptions import SPM1DError
from spm1d.stats._glm.design import from_formula
from spm1d.stats._glm.design.designs import FORMULA


def _same_spms(a, b):
    a = list(a) if isinstance(a, list) else [a]
    b = list(b) if isinstance(b, list) else [b]
    assert len(a) == len(b)
    for x, y in zip(a, b):
        assert x.STAT == y.STAT
        assert np.allclose( x.z, y.z )
        assert np.allclose( np.asarray(x.df, float), np.asarray(y.df, float) )


@pytest.mark.parametrize('Q', [1, 101])
def test_a_one_way_formula_is_the_one_way_design(Q):
    kw   = dict(fwhm=20) if Q > 1 else {}
    y, A = rng.anova1( nlevels=3, nsubj=8, Q=Q, seed=0, **kw )
    y    = y.ravel() if Q == 1 else y
    d    = from_formula( 'A', dict(A=A) )
    assert d._testname == 'anova1'
    assert d == stats.anova1( y, A ).design
    _same_spms( stats.formula( 'y ~ A', dict(y=y, A=A) ), stats.anova1( y, A ) )


def test_two_and_three_way_formulas():
    y, A, B = rng.anova2( nlevels=(2, 3), nsubj=6, Q=101, fwhm=20, seed=0 )
    assert from_formula( 'A * B', dict(A=A, B=B) )._testname == 'anova2'
    assert from_formula( 'A + B + A:B', dict(A=A, B=B) )._testname == 'anova2'
    _same_spms( stats.formula( 'y ~ A * B', dict(y=y, A=A, B=B) ), stats.anova2( y, A, B ) )
    y, A, B, C = rng.anova3( nlevels=(2, 2, 2), nsubj=5, Q=1, seed=0 )
    assert from_formula( 'A * B * C', dict(A=A, B=B, C=C) )._testname == 'anova3'
    _same_spms( stats.formula( 'y ~ A * B * C', dict(y=y.ravel(), A=A, B=B, C=C) ), stats.anova3( y.ravel(), A, B, C ) )


def test_nested_formulas():
    A = np.repeat( [0, 1, 2], 8 )
    B = np.repeat( np.arange(6), 4 )
    y = np.random.default_rng( 0 ).standard_normal( 24 )
    assert from_formula( 'A / B', dict(A=A, B=B) )._testname == 'anova2nested'
    _same_spms( stats.formula( 'y ~ A / B', dict(y=y, A=A, B=B) ), stats.anova2nested( y, A, B ) )
    C = np.repeat( np.arange(12), 2 )
    assert from_formula( 'A / B / C', dict(A=A, B=B, C=C) )._testname == 'anova3nested'


def test_ancova_and_regression_formulas():
    y, A, x = rng.ancova( nlevels=(3,), nsubj=8, Q=101, fwhm=20, slopes=0.5, seed=0 )
    assert from_formula( 'A + x', dict(A=A, x=x) )._testname == 'ancova'
    _same_spms( stats.formula( 'y ~ A + x', dict(y=y, A=A, x=x) ), stats.ancova( y, A, x ) )
    assert from_formula( 'x', dict(x=x) )._testname == 'regress'
    _same_spms( stats.formula( 'y ~ x', dict(y=y, x=x) ), stats.regress( y, x ) )


@pytest.mark.parametrize('proc,nlevels', [('anova1rm', 3), ('anova2rm', (2, 3)), ('anova2onerm', (2, 3)),
                                          ('anova3rm', (2, 2, 2)), ('anova3onerm', (2, 2, 2)), ('anova3tworm', (2, 2, 2))])
def test_repeated_measures_formulas_route_to_the_named_design(proc, nlevels):
    out    = getattr( rng, proc )( nlevels=nlevels, nsubj=5, Q=1, seed=0 )
    y, *F, S = out
    names  = ['A', 'B', 'C'][:len(F)]
    data   = dict( zip(names, F) );  data['SUBJ'] = S
    d      = from_formula( ' * '.join(names), data, subject='SUBJ' )
    assert d._testname == proc
    with warnings.catch_warnings():
        warnings.simplefilter( 'ignore' )
        data['y'] = y.ravel()
        _same_spms( stats.formula( 'y ~ ' + ' * '.join(names), data, subject='SUBJ', cov_model='iid' ),
                    getattr( stats, proc )( y.ravel(), *F, S, cov_model='iid' ) )


def test_between_subject_factors_come_first_whatever_the_formula_order():
    y, A, B, S = rng.anova2onerm( nlevels=(2, 3), nsubj=5, Q=1, seed=0 )
    d1 = from_formula( 'A * B', dict(A=A, B=B, SUBJ=S), subject='SUBJ' )
    d2 = from_formula( 'B * A', dict(A=A, B=B, SUBJ=S), subject='SUBJ' )
    assert d1._testname == d2._testname == 'anova2onerm'
    assert d1 == d2
    assert d1.variables == d2.variables == ('A', 'B')


def _extra_ss_F(y, X_full, cols_term):
    '''The F for a term:  extra sum of squares of its columns given all others.'''
    y  = np.atleast_2d( y.T ).T                        # (J, Q)
    Xr = np.delete( X_full, cols_term, axis=1 )
    def sse(X):
        b = np.linalg.lstsq( X, y, rcond=None )[0]
        return ( (y - X @ b)**2 ).sum( axis=0 )
    ss_f, ss_r = sse( X_full ), sse( Xr )
    df1 = np.linalg.matrix_rank( X_full ) - np.linalg.matrix_rank( Xr )
    df2 = y.shape[0] - np.linalg.matrix_rank( X_full )
    return ( (ss_r - ss_f) / df1 ) / ( ss_f / df2 ), (df1, df2)


@pytest.mark.parametrize('Q', [1, 101])
@pytest.mark.parametrize('formula', ['A + B', 'A * x', 'A * B + x', 'x + w', 'A + x + w + A:w'])
def test_a_general_design_tests_each_term_adjusted_for_the_others(Q, formula):
    r    = np.random.default_rng( 1 )
    J    = 36
    data = dict( A=np.repeat([0, 1, 2], 12), B=np.tile([0, 1], 18),
                 x=r.standard_normal(J), w=r.standard_normal(J) )
    y    = r.standard_normal( J ) if Q == 1 else r.standard_normal( (J, Q) )
    d    = from_formula( formula, data )
    assert isinstance( d, FORMULA )
    FF   = stats.formula( 'y ~ ' + formula, dict(data, y=y), cov_model='iid' )   # the reference below is the iid F
    FF   = list(FF) if isinstance(FF, list) else [FF]
    terms = [ t for t in d.terms if t != 'intercept' ]
    assert len( FF ) == len( terms )
    for spm, t in zip( FF, terms ):
        cols       = list( range(d.terms[t].start, d.terms[t].stop) )
        F_ref, df  = _extra_ss_F( y, d.X, cols )
        assert np.allclose( spm.z, F_ref.ravel() if Q > 1 else F_ref[0] )
        assert tuple( int(v) for v in spm.df ) == df


def test_the_general_design_is_full_rank_with_labelled_terms():
    data = dict( A=np.repeat([0, 1, 2], 4), x=np.linspace(-1, 1, 12) )
    d    = from_formula( 'A * x', data )
    assert np.linalg.matrix_rank( d.X ) == d.X.shape[1]
    assert list( d.terms ) == ['intercept', 'A', 'x', 'A:x']
    assert [ c.name for c in d.contrasts ] == ['Main A', 'x', 'Interaction A:x']


def test_string_and_forced_factors():
    data = dict( g=np.array(['ctl'] * 6 + ['trt'] * 6), n=np.tile([1, 2, 3], 4).astype(float) )
    with warnings.catch_warnings():
        warnings.simplefilter( 'ignore' )                            # two-level one-way ANOVA warns
        assert from_formula( 'g', data )._testname == 'anova1'      # strings are a factor
    assert from_formula( 'n', data )._testname == 'regress'         # floats are a covariate
    assert from_formula( 'C(n)', data )._testname == 'anova1'       # C() forces a factor


def test_an_unknown_variable_is_named():
    with pytest.raises(SPM1DError, match='"B"'):
        from_formula( 'A * B', dict(A=np.repeat([0, 1], 5)) )


def test_a_subject_on_a_non_named_model_is_refused_as_a_mixed_model():
    y, A, S = rng.anova1rm( nlevels=3, nsubj=6, Q=1, seed=0 )
    x = np.random.default_rng( 0 ).standard_normal( A.size )
    with pytest.raises(ValueError, match='not one of the repeated-measures designs'):
        from_formula( 'A + x', dict(A=A, x=x, SUBJ=S), subject='SUBJ' )


def test_the_response_is_named_on_the_left():
    y, A = rng.anova1( nlevels=3, nsubj=6, Q=1, seed=0 )
    with pytest.raises(SPM1DError, match='response'):
        stats.formula( 'A', dict(A=A, y=y.ravel()) )
    with pytest.raises(SPM1DKeywordError, match='response'):
        stats.formula( 'A', dict(A=A), response=y.ravel() )


def test_a_general_design_gets_one_variance_per_cell():
    y = np.random.default_rng( 0 ).standard_normal( 24 )
    A = np.repeat( [0, 1, 2], 8 );  B = np.tile( [0, 1], 12 );  x = np.linspace( -1, 1, 24 )
    d = from_formula( 'A + B + x', dict(A=A, B=B, x=x) )
    assert isinstance( d, FORMULA )
    QQ = d.get_variance_model( 'unstructured' )
    assert len( QQ ) == 6 and QQ.labels[0] == 'cell=(0, 0)'
    assert d.get_variance_model( 'iid' ) is None
    FF  = stats.formula( 'y ~ A + B + x', dict(y=y, A=A, B=B, x=x) )
    FF0 = stats.formula( 'y ~ A + B + x', dict(y=y, A=A, B=B, x=x), cov_model='iid' )
    assert FF[0]._model.QQ is not None and FF0[0]._model.QQ is None
    assert not np.allclose( [f.df[1] for f in FF], [f.df[1] for f in FF0] )
    d2 = from_formula( 'A * B', dict(A=A, B=B) )
    assert np.allclose( np.sum( [q for q in d2.get_variance_model('unstructured')], axis=0 ),
                        np.sum( [q for q in QQ], axis=0 ) )


def test_a_general_design_without_factors_is_iid_only():
    data = dict( y=np.random.default_rng(0).standard_normal(12), x=np.linspace(-1, 1, 12), w=np.linspace(0, 3, 12) ** 2 )
    FF = stats.formula( 'y ~ x + w', data )
    assert FF[0]._model.QQ is None
    with pytest.raises(SPM1DError, match='no factor'):
        stats.formula( 'y ~ x + w', data, cov_model='unstructured' )


def test_a_cell_with_one_observation_refuses_the_cell_variances():
    A = np.repeat( [0, 1, 2], 4 );  B = np.array( [0, 1, 1, 1] * 3 );  x = np.linspace( -1, 1, 12 )
    data = dict( y=np.random.default_rng(0).standard_normal(12), A=A, B=B, x=x )
    with pytest.raises(SPM1DError, match='at least two observations'):
        stats.formula( 'y ~ A + B + x', data )
    stats.formula( 'y ~ A + B + x', data, cov_model='iid' )


def test_a_general_design_result_round_trips_through_a_dictionary():
    from spm1d._results._base import _SPM
    data = dict( A=np.repeat([0, 1, 2], 4), x=np.linspace(-1, 1, 12) )
    y    = np.random.default_rng( 0 ).standard_normal( (12, 51) )
    data['y'] = y
    FF   = stats.formula( 'y ~ A * x', data )
    for spm in FF:
        back = _SPM._from_dict( spm._to_dict() )
        assert back == spm
        assert isinstance( back.design, FORMULA ) and back.design.terms == spm.design.terms
