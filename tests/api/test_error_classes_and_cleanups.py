'''
SPM1D error classes.
'''

import copy
import pickle
import numpy as np
import pytest
import spm1d
from spm1d.exceptions import SPM1DError, SPM1DKeywordError, SPM1DNotImplementedError, SPM1DAttributeError, SPM1DKeyError

rng = np.random.default_rng( 0 )
J, Q = 12, 21
y   = rng.standard_normal( (J, Q) )
y0  = y[:, 0]
A   = np.repeat( [0, 1, 2], 4 )
B   = np.tile( [0, 1], 6 )
S   = np.tile( np.arange(4), 3 )
x   = rng.standard_normal( J )
Y   = rng.standard_normal( (J, 2) )


def _glm_design():
    X = np.zeros( (J, 3) )
    X[ np.arange(J), A ] = 1
    return X


class TestNotImplemented:

    def test_the_class_is_both_spm1d_and_builtin(self):
        assert issubclass( SPM1DNotImplementedError, SPM1DError )
        assert issubclass( SPM1DNotImplementedError, NotImplementedError )

    @pytest.mark.parametrize('name', ['ancova', 'mancova', 'manova2'])
    def test_no_permuter_raises_the_spm1d_error(self, name):
        if name == 'ancova':
            spm = spm1d.stats.ancova( y0, A, x, cov_model='iid' )
        elif name == 'mancova':
            spm = spm1d.stats.mancova( Y, A, x )
        else:
            spm = spm1d.stats.manova2( Y, A, B )
        with pytest.raises( SPM1DNotImplementedError, match=name ):
            spm.inference( 0.05, method='perm', nperm=20 )

    def test_glm_and_formula_results_raise_the_spm1d_error(self):
        G = spm1d.stats.glm( y0, _glm_design(), np.eye(3) )
        with pytest.raises( SPM1DNotImplementedError, match='glm' ):
            G.inference( 0.05, method='perm', nperm=20 )
        F = spm1d.stats.formula( 'y ~ A', dict(y=y0, A=A) )
        with pytest.raises( SPM1DNotImplementedError ):
            F.inference( 0.05, method='perm', nperm=20 )

    def test_inference_on_an_inferred_result_is_a_missing_attribute(self):
        ti = spm1d.stats.ttest( y ).inference( 0.05 )
        with pytest.raises( SPM1DAttributeError, match='SPMi1D object has no attribute "inference"' ):
            ti.inference( 0.05 )
        with pytest.raises( AttributeError ):           # the dual subclass
            ti.inference( 0.05 )
        assert not hasattr( ti, 'inference' )

    def test_the_other_former_builtin_sites(self):
        with pytest.raises( SPM1DNotImplementedError ):
            spm1d.stats.nonparam.ttest( y )
        with pytest.raises( SPM1DNotImplementedError ):
            spm1d.util.get_dataset( 'x' )
        with pytest.raises( SPM1DNotImplementedError, match='1D' ):
            spm1d.stats.eqvartest( y0[:6], y0[6:] )


class TestListIndexing:

    def test_slicing_raises_spm1d_error(self):
        FF = spm1d.stats.anova2( y, A, B )
        with pytest.raises( SPM1DError, match='Slicing' ):
            FF[0:2]
        FFi = FF.inference( 0.05 )
        with pytest.raises( SPM1DError, match='Slicing' ):
            FFi[:1]

    def test_unknown_label_raises_spm1d_key_error(self):
        FF = spm1d.stats.anova2( y, A, B )
        with pytest.raises( SPM1DKeyError, match='Main X' ) as e:
            FF['Main X']
        assert isinstance( e.value, KeyError )
        assert "'Main A'" in str( e.value )             # the plain message, not KeyError's quoting
        ys = y0 + 5.0 * (A == 2)                        # a clear effect, so post hoc runs
        PH = spm1d.stats.anova1( ys, A, cov_model='iid' ).inference( 0.05 ).posthoc()
        with pytest.raises( SPM1DKeyError, match='A0 - A9' ):
            PH['A0 - A9']


class TestAttributeHints:

    def test_objects_suggest_the_closest_name(self):
        t = spm1d.stats.ttest( y )
        with pytest.raises( SPM1DAttributeError, match='Did you mean "inference"' ):
            t.inferrence( 0.05 )
        with pytest.raises( SPM1DAttributeError, match='Did you mean "factors"' ):
            spm1d.stats.anova1( y, A ).design.factorz
        with pytest.raises( SPM1DAttributeError, match='Did you mean "zc"' ):
            t.inference( 0.05 )._iresults.zcc
        with pytest.raises( SPM1DAttributeError ):
            spm1d.stats.anova2( y, A, B ).nope
        with pytest.raises( SPM1DAttributeError ):
            spm1d.stats.ci_onesample( y, 0.05 ).nope

    def test_modules_suggest_the_closest_name(self):
        with pytest.raises( SPM1DAttributeError, match='Did you mean "anova1"' ):
            spm1d.stats.anova11
        for mod in (spm1d.plot, spm1d.util, spm1d.io):
            with pytest.raises( SPM1DAttributeError ):
                mod.no_such_name
        with pytest.raises( AttributeError ):
            spm1d.rng.no_such_name

    def test_the_error_is_an_attribute_error_so_probes_keep_working(self):
        t = spm1d.stats.ttest( y )
        assert issubclass( SPM1DAttributeError, AttributeError )
        assert not hasattr( t, 'nope' )
        assert getattr( t, 'nope', 'default' ) == 'default'
        assert getattr( spm1d.stats, 'nope', None ) is None
        copy.deepcopy( t )
        pickle.loads( pickle.dumps( t ) )
        ti = t.inference( 0.05 )
        copy.deepcopy( ti )


class TestDirn:

    @pytest.mark.parametrize('dirn', [-1, 0, 1])
    def test_dirn_is_refused_on_f_and_t2_results_1d(self, dirn):
        with pytest.raises( SPM1DKeywordError, match='dirn' ):
            spm1d.stats.anova1( y, A ).inference( 0.05, dirn=dirn )
        with pytest.raises( SPM1DKeywordError, match='dirn' ):
            spm1d.stats.hotellings( np.dstack([y, y[:, ::-1]]) ).inference( 0.05, dirn=dirn )

    def test_dirn_is_refused_on_f_results_0d(self):
        with pytest.raises( SPM1DKeywordError, match='dirn' ):
            spm1d.stats.anova1( y0, A ).inference( 0.05, dirn=1 )

    def test_fwhm_is_not_listed_as_accepted(self):
        with pytest.raises( SPM1DKeywordError ) as e:
            spm1d.stats.ttest( y ).inference( 0.05, fwhm=10 )
        assert 'plus alpha and roi' in str( e.value )
        assert 'fwhm)' not in str( e.value )


class TestCleanups:

    def test_subject_keyword_is_subj_everywhere(self):
        yy = rng.standard_normal( 24 )
        a, b, s = np.tile( [0, 0, 0, 1, 1, 1], 4 ), np.tile( [0, 1, 2], 8 ), np.repeat( np.arange(4), 6 )
        spm1d.stats.anova2rm( y=yy, A=a, B=b, SUBJ=s ).test_sphericity()
        with pytest.raises( SPM1DError, match='SUBJ' ):
            spm1d.stats.anova2rm( yy, a, b, S=s )
        yy3 = rng.standard_normal( 48 )
        a3, b3, c3, s3 = np.tile( [0, 0, 0, 1, 1, 1], 8 ), np.tile( [0, 1, 2], 16 ), np.tile( np.repeat([0, 1], 6), 4 ), np.repeat( np.arange(4), 12 )
        spm1d.stats.anova3rm( y=yy3, A=a3, B=b3, C=c3, SUBJ=s3 )
        for name in ('anova2onerm', 'anova3onerm', 'anova3tworm'):
            fn = getattr( spm1d.stats, name )
            FF = fn( yy3, a3, b3, c3, s3 ) if name != 'anova2onerm' else fn( yy, a, b, s )
            assert [ f.name  for f in FF.design.factors  if f.name not in ('A', 'B', 'C') ] == ['SUBJ']

    def test_dead_names_are_gone(self):
        from spm1d import _results
        assert not hasattr( _results, 'SPMFList' ) and not hasattr( _results, 'SPMFiList' )
        assert not hasattr( _results.lists, 'SPMFList' )
        assert not hasattr( spm1d.stats, '_testnames' )
        assert not hasattr( spm1d.stats.anova2( y, A, B ), 'set_factor_names' )
