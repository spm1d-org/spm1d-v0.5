'''
Return types and labels of formula, glm and the named procedures.
'''

import warnings
import numpy as np
import pytest

import spm1d
from spm1d.exceptions import SPM1DPostHocError, SPM1DError, SPM1DKeywordError, SPM1DTypeError, SPM1DUserWarning, SPM1DKeyError


rng = np.random.default_rng( 3 )
J   = 24
y   = rng.standard_normal( J )
y1  = rng.standard_normal( (J, 31) )
A   = np.repeat( [0, 1, 2], 8 )
B   = np.tile( [0, 1], 12 )
x   = rng.standard_normal( J )
S   = np.tile( np.arange( 8 ), 3 )
Y   = rng.standard_normal( (J, 3) )


class TestFnName:

    def test_the_named_procedures_report_their_own_name(self):
        assert spm1d.stats.ttest2( y[:12], y[12:] ).fn_name == 'ttest2'
        FF = spm1d.stats.anova2( y, A, B, cov_model='iid' )
        assert FF.fn_name == 'anova2' and FF[0].fn_name == 'anova2'
        assert FF.inference( 0.05 ).fn_name == 'anova2'
        assert 'fn_name' in repr( FF ) and 'testname' not in repr( FF )

    def test_formula_results_say_formula_and_carry_the_formula(self):
        FF = spm1d.stats.formula( 'y ~ A * B', dict(y=y, A=A, B=B), cov_model='iid' )
        assert FF.fn_name == 'formula' and FF.formula == 'y ~ A * B'
        assert FF[0].fn_name == 'formula' and FF[0].formula == 'y ~ A * B'
        assert FF._testname == 'anova2'                      # the design it was recognized as
        FFi = FF.inference( 0.05 )
        assert FFi.fn_name == 'formula' and FFi.formula == 'y ~ A * B'
        assert 'formula  : y ~ A * B' in repr( FF ) and 'formula' in repr( FFi[0] )

    def test_only_formula_results_have_a_formula(self):
        t  = spm1d.stats.ttest( y )
        FF = spm1d.stats.anova2( y, A, B, cov_model='iid' )
        assert not hasattr( t, 'formula' ) and not hasattr( FF, 'formula' )
        with pytest.raises( AttributeError ):
            FF.formula

    def test_testname_is_gone_from_the_public_api(self):
        t = spm1d.stats.ttest( y )
        assert not hasattr( t, 'testname' )
        with pytest.raises( AttributeError ):
            t.testname


class TestFormulaEntryPoint:

    def test_glm_takes_arrays_only(self):
        X = np.column_stack( [A == 0, A == 1, A == 2] ).astype( float )
        with pytest.raises( SPM1DError ):
            spm1d.stats.glm( 'y ~ A', dict(y=y, A=A) )
        for kw in ('response', 'subject', 'multivariate', 'cov_model'):
            with pytest.raises( SPM1DKeywordError, match=kw ):
                spm1d.stats.glm( y, X, [1, -1, 0], **{kw: None} )

    def test_a_formula_must_name_its_response(self):
        with pytest.raises( SPM1DError, match='response' ):
            spm1d.stats.formula( 'A * B', dict(y=y, A=A, B=B) )
        with pytest.raises( SPM1DKeywordError, match='response' ):
            spm1d.stats.formula( 'A * B', dict(A=A, B=B), response=y )

    def test_bad_arguments_are_spm1d_errors(self):
        with pytest.raises( SPM1DTypeError ):
            spm1d.stats.formula( 3, dict(y=y, A=A) )
        with pytest.raises( SPM1DError ):
            spm1d.stats.formula( 'y ~ A' )
        with pytest.raises( SPM1DTypeError ):
            spm1d.stats.formula( 'y ~ A', [y, A] )
        with pytest.raises( SPM1DKeywordError ):
            spm1d.stats.formula( 'y ~ A', dict(y=y, A=A), foo=1 )

    def test_a_one_term_formula_is_a_single_spm(self):
        f = spm1d.stats.formula( 'y ~ A', dict(y=y, A=A) )
        assert not isinstance( f, list ) and f.name == 'Main A'
        g = spm1d.stats.formula( 'y ~ x', dict(y=y, x=x) )
        assert not isinstance( g, list ) and g.name == 'x' and g._testname == 'regress'
        m = spm1d.stats.formula( 'Y ~ x', dict(Y=Y, x=x), multivariate=True )
        assert not isinstance( m, list ) and m.fn_name == 'formula'

    def test_a_two_level_one_factor_formula_warns_like_the_named_procedure(self):
        with pytest.warns( SPM1DUserWarning, match='ttest2' ):
            spm1d.stats.formula( 'y ~ B', dict(y=y, B=B) )
        with pytest.warns( SPM1DUserWarning, match='ttest_paired' ):
            spm1d.stats.formula( 'y ~ B', dict(y=y, B=np.repeat([0, 1], 12), S=np.tile(np.arange(12), 2)), subject='S' )
        with pytest.warns( SPM1DUserWarning, match='hotellings2' ):
            spm1d.stats.formula( 'Y ~ B', dict(Y=Y, B=B), multivariate=True )
        with warnings.catch_warnings():                                          # two levels plus a covariate is not a two-sample test
            warnings.simplefilter( 'error', SPM1DUserWarning )
            spm1d.stats.formula( 'Y ~ B + x', dict(Y=Y, B=B, x=x), multivariate=True )

    def test_formula_results_keep_the_variable_names(self):
        yy = y.copy();  yy[A == 2] += 4                                  # an effect, for the post hoc test below
        FF = spm1d.stats.formula( 'y ~ supp * dose', dict(y=yy, supp=A, dose=B), cov_model='iid' )
        assert FF.effect_labels == ('Main supp', 'Main dose', 'Interaction supp:dose')
        assert FF.effect_labels_short == ('supp', 'dose', 'supp:dose')
        assert FF['supp:dose'] is FF[2] and FF['Interaction supp:dose'] is FF[2]
        assert [f.name for f in FF.design.factors] == ['supp', 'dose']
        G = spm1d.stats.formula( 'y ~ supp + dose + x', dict(y=y, supp=A, dose=B, x=x), cov_model='iid' )
        assert G.effect_labels == ('Main supp', 'Main dose', 'x')
        assert [f.name for f in G.design.factors] == ['supp', 'dose']       # no upper-casing
        with pytest.raises( SPM1DPostHocError, match='spm1d.stats.formula' ):
            FF.inference( 0.05 ).posthoc( 'supp' )

    def test_a_repeated_measures_formula_names_its_factors_too(self):
        yy = rng.standard_normal( 24 )
        a  = np.repeat( [0, 1, 2], 8 );  s = np.tile( np.arange( 8 ), 3 )
        f  = spm1d.stats.formula( 'yy ~ cond', dict(yy=yy, cond=a, subj=s), subject='subj', cov_model='iid' )
        assert f.name == 'Main cond' and f._testname == 'anova1rm'
        assert [ff.name for ff in f.design.factors] == ['cond', 'SUBJ']


class TestFactorLabels:

    def test_the_named_procedures_take_no_factor_labels(self):
        with pytest.raises( SPM1DKeywordError, match='factor_labels' ):
            spm1d.stats.anova2( y, A, B, cov_model='iid', factor_labels=('supp', 'dose') )
        with pytest.raises( SPM1DKeywordError, match='factor_labels' ):
            spm1d.stats.manova1( Y, A, factor_labels=('grp',) )

    def test_the_default_labels_are_letters(self):
        FF = spm1d.stats.anova2( y, A, B, cov_model='iid' )
        assert FF.effect_labels == ('Main A', 'Main B', 'Interaction A:B')
        assert FF.effect_labels_short == ('A', 'B', 'A:B')
        assert FF['A:B'] is FF[2]
        with pytest.raises( SPM1DKeyError ):
            FF['AB']

    def test_the_labels_survive_hdf5(self, tmp_path):
        G  = spm1d.stats.formula( 'y ~ supp * dose', dict(y=y, supp=A, dose=B), cov_model='iid' )
        g  = str( tmp_path / 'g.h5' )
        spm1d.io.save( g, G )
        back = spm1d.io.load( g )
        assert back.effect_labels == G.effect_labels and back.fn_name == 'formula' and back.formula == 'y ~ supp * dose'


class TestGLMNames:

    X = np.column_stack( [A == 0, A == 1, A == 2] ).astype( float )

    def test_contrasts_are_named_by_position(self):
        t = spm1d.stats.glm( y, self.X, [1, -1, 0] )
        assert t.name == 'contrast 0' and t._name_short == 'c0'
        assert 'name    : contrast 0' in repr( t )
        FF = spm1d.stats.glm( y, self.X, [np.array([1, -1, 0]), np.array([0, 1, -1])] )
        assert FF.effect_labels == ('contrast 0', 'contrast 1')
        assert FF.effect_labels_short == ('c0', 'c1')
        assert FF['c1'] is FF[1] and FF['contrast 1'] is FF[1]
        assert FF.fn_name == 'glm'
        r = repr( FF )
        assert 'Contrasts' in r and 'ncontrasts : 2' in r and 'nfactors' not in r and 'neffects' not in r

    def test_a_list_may_mix_t_and_f_contrasts(self):
        C2 = np.array( [[1, -1, 0], [0, 1, -1]] ).T
        FF = spm1d.stats.glm( y, self.X, [np.array([1, -1, 0]), C2] )
        assert [f.STAT for f in FF] == ['T', 'F']
        assert 'STAT       : T and F' in repr( FF )
        FFi = FF.inference( 0.05 )
        assert [f.STAT for f in FFi] == ['T', 'F'] and all( f.isinference for f in FFi )
        assert spm1d.stats.glm( y1, self.X, [np.array([1, -1, 0]), C2] ).dim == 1

    def test_one_contrast_in_a_list_collapses(self):
        assert not isinstance( spm1d.stats.glm( y, self.X, [np.array([1, -1, 0])] ), list )

    def test_regress_names_its_contrast(self):
        assert spm1d.stats.regress( y, x ).name == 'x'
        assert spm1d.stats.cca( Y, x ).name == 'x'


def test_mancova_is_a_single_spm():
    m = spm1d.stats.mancova( Y, A, x )
    assert not isinstance( m, list ) and m.STAT == 'F' and m.name == 'Main A'
    assert m.inference( 0.05 ).fn_name == 'mancova'


def test_two_level_notes_for_the_one_way_designs():
    yy = rng.standard_normal( 16 );  a = np.repeat( [0, 1], 8 );  s = np.tile( np.arange( 8 ), 2 )
    with pytest.warns( SPM1DUserWarning, match='ttest2' ):
        spm1d.stats.anova1( yy, a )
    with pytest.warns( SPM1DUserWarning, match='ttest_paired' ):
        spm1d.stats.anova1rm( yy, a, s )
    with pytest.warns( SPM1DUserWarning, match='hotellings2' ):
        spm1d.stats.manova1( rng.standard_normal( (16, 3) ), a )
