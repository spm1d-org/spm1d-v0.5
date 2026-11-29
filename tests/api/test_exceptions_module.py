'''
The spm1d.exceptions module.
'''

import ast
import pathlib
import numpy as np
import pytest
import spm1d
from spm1d import exceptions as exc


rng = np.random.default_rng( 0 )
J, Q = 12, 21
y   = rng.standard_normal( (J, Q) )
A   = np.repeat( [0, 1, 2], 4 )
B   = np.tile( [0, 1], 6 )


class TestModule:

    def test_the_module_imports_nothing_from_spm1d(self):
        tree = ast.parse( pathlib.Path( exc.__file__ ).read_text() )
        for node in ast.walk( tree ):
            assert not isinstance( node, (ast.Import, ast.ImportFrom) ), ast.dump( node )

    def test_every_class_is_public_there_and_derives_from_the_bases(self):
        names = [n for n in dir( exc ) if n.startswith( 'SPM1D' )]
        assert len( names ) == 19
        for n in names:
            cls = getattr( exc, n )
            assert issubclass( cls, (exc.SPM1DError, exc.SPM1DUserWarning, exc.SPM1DDeprecationWarning) )
        assert issubclass( exc.SPM1DFileError, exc.SPM1DError )
        assert issubclass( exc.SPM1DInternalError, exc.SPM1DError ) and issubclass( exc.SPM1DInternalError, RuntimeError )
        assert issubclass( exc.SPM1DRngError, exc.SPM1DError )

    def test_settings_does_not_re_export_the_classes(self):
        import importlib
        cfgmod = importlib.import_module( 'spm1d._settings' )
        assert not [n for n in dir( cfgmod ) if n.startswith( 'SPM1D' ) and n != 'SPM1DSettings']
        with pytest.raises( ImportError ):
            from spm1d._settings import SPM1DError   # noqa: F401

    def test_the_warning_messages_name_the_module(self):
        with pytest.warns( exc.SPM1DUncorrWarning, match='spm1d.exceptions.SPM1DUncorrWarning' ):
            spm1d.stats.ttest( y ).inference( 0.05, method='uncorr' )


class TestRng:

    def test_a_bad_attribute_name_is_an_spm1d_error_with_a_hint(self):
        with pytest.raises( exc.SPM1DAttributeError, match='Did you mean "anova1"' ):
            spm1d.rng.anova_1
        assert not hasattr( spm1d.rng, 'anova_1' )

    def test_rng_errors_derive_from_the_package_error(self):
        with pytest.raises( exc.SPM1DRngError ):
            spm1d.rng.ANOVA( (2, 3), nsubj=0 )
        with pytest.raises( exc.SPM1DError ):
            spm1d.rng.ANOVA( (2, 3), nsubj=0 )
        assert spm1d.rng.SPM1DRngError is exc.SPM1DRngError


class TestFormerGenericErrors:

    def test_plot_functions(self):
        import matplotlib
        matplotlib.use( 'Agg' )
        spm  = spm1d.stats.ttest( y )
        spmi = spm.inference( 0.05 )
        with pytest.raises( exc.SPM1DTypeError, match='inference result' ):
            spm1d.plot.plot_cluster_barh( spm )
        with pytest.raises( exc.SPM1DNotImplementedError, match='0D result has no clusters' ):
            spm1d.plot.plot_cluster_barh( spm1d.stats.ttest( y[:, 0] ).inference( 0.05 ) )
        with pytest.raises( exc.SPM1DError, match='loc must be None' ):
            spm1d.plot.plot_cluster_barh( spmi, loc='x' )
        with pytest.raises( exc.SPM1DError, match='bar_ax_loc must be None' ):
            spm1d.plot.plot_spmi( spmi, with_bars=True, bar_ax_loc='x' )
        with pytest.raises( exc.SPM1DNotImplementedError, match='Effect plots are for 1D' ):
            spm1d.plot.plot_effect( spm1d.stats.ttest( y[:, 0] ) )
        with pytest.raises( exc.SPM1DError, match='"style" must be' ):
            spm1d.stats.anova1( y, A ).plot_effect( style='x' )
        with pytest.raises( exc.SPM1DError, match='holds no results' ):
            spm1d.plot.plot_effects( [] )

    def test_other_direct_calls(self):
        FF = spm1d.stats.anova2( y, A, B )
        with pytest.raises( exc.SPM1DError, match='expected 3 labels' ):
            FF.set_effect_labels( ['a', 'b'] )
        with pytest.raises( exc.SPM1DError, match='unknown design' ):
            spm1d.stats._glm.design.from_name( 'anova9', nlevels=(3,) )
        builder = spm1d.stats._glm.design.DesignBuilder( dict(A=A, B=B) )
        with pytest.raises( exc.SPM1DKeyError, match='no variable named "C"' ):
            builder['C']
        with pytest.raises( exc.SPM1DError, match='needs a variable for its' ):
            builder.build( 'anova2', 'A' )
        with pytest.raises( exc.SPM1DError, match='components but' ):
            spm1d.stats._glm.design.VarianceComponents( [np.eye( J ), np.eye( J )], labels=['a'] )
        with pytest.raises( exc.SPM1DError, match='valtype must be one of' ):
            spm1d.util._val.FPRValidator( spm1d.stats.ttest, spm1d.rng.TTEST( nsubj=8 ), valtype='x' )
        with pytest.raises( exc.SPM1DNotImplementedError, match='1-, 2- and 3-way' ):
            spm1d.stats._glm.design.contrasts.nlevels2contrasts( (2, 2, 2, 2) )

    def test_a_damaged_file_is_a_file_error(self, tmp_path):
        import h5py
        fname = str( tmp_path / 'spm.h5' )
        spm1d.io.save( fname, spm1d.stats.ttest( y ).inference( 0.05 ) )
        with h5py.File( fname, 'a' ) as f:
            groups = []
            f.visititems( lambda name, obj: groups.append( obj ) if 'STAT' in obj.attrs else None )
            assert groups
            for g in groups:
                g.attrs['STAT'] = 'Q'
        with pytest.raises( exc.SPM1DFileError, match='unknown test statistic' ):
            spm1d.io.load( fname )

    def test_the_internal_checks_are_internal_errors(self):
        with pytest.raises( exc.SPM1DError, match='Unknown statistic' ):
            spm1d.prob.rft( 'Z', np.zeros( Q ), (1, 10), 10.0, 5.0 )
        with pytest.raises( exc.SPM1DError, match='Unknown statistic' ):
            spm1d.prob.param( 'Z', 1.0, (1, 10) )
