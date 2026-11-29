'''
Inference results have no "inference" method.
'''

import numpy as np
import pytest
import spm1d
from spm1d.exceptions import SPM1DAttributeError
from spm1d._results.spm import SPM0D
from spm1d._results.spm import SPM1D
from spm1d._results.spmi import SPMi0D
from spm1d._results.spmi import SPMi1D
from spm1d._results.lists import SPMList, SPMiList, SPMPostHocList, SPMPostHocListMV


rng = np.random.default_rng(0)
y1  = rng.normal( size=(12, 41) )
y0  = y1[:, 20]
A   = np.repeat( [0, 1, 2], 4 )
B   = np.tile( [0, 1], 6 )


def _check(obj, clsname):
    assert not hasattr( obj, 'inference' )
    with pytest.raises( SPM1DAttributeError, match=f'{clsname} object has no attribute "inference". If you wish to conduct inference with different options' ) as e:
        obj.inference( 0.05 )
    assert "t.inference(0.05, method='perm', nperm=10000)" in str( e.value )
    assert isinstance( e.value, AttributeError )


def test_the_inference_classes_do_not_inherit_from_the_test_statistic_classes():
    assert not issubclass( SPMi1D, SPM1D ) and not issubclass( SPMi0D, SPM0D ) and not issubclass( SPMiList, SPMList )
    assert hasattr( SPM1D, 'inference' ) and hasattr( SPM0D, 'inference' ) and hasattr( SPMList, 'inference' )
    for cls in (SPMi1D, SPMi0D, SPMiList, SPMPostHocList, SPMPostHocListMV):
        assert 'inference' not in dir( cls )


def test_single_results():
    t  = spm1d.stats.ttest( y1 )
    ti = t.inference( 0.05 )
    assert isinstance( ti, SPMi1D ) and not isinstance( ti, SPM1D )
    _check( ti, 'SPMi1D' )
    ti0 = spm1d.stats.ttest( y0 ).inference( 0.05 )
    assert isinstance( ti0, SPMi0D ) and not isinstance( ti0, SPM0D )
    _check( ti0, 'SPMi0D' )
    for name in ('z', 'df', 'STAT', 'residuals', 'fwhm', 'resels', 'Q', 'plot', 'plot_design', 'test_normality', 'write_to_h5group', 'effect_size'):
        assert hasattr( ti, name ), name
    for name in ('z', 'df', 'STAT', 'residuals', 'plot_design', 'test_normality', 'write_to_h5group', 'effect_size'):
        assert hasattr( ti0, name ), name


def test_lists_and_post_hoc_lists():
    FF  = spm1d.stats.anova2( y1, A, B, cov_model='iid' )
    FFi = FF.inference( 0.05 )
    assert isinstance( FFi, SPMiList ) and not isinstance( FFi, SPMList )
    _check( FFi, 'SPMiList' )
    for name in ('plot', 'plot_cluster_patches', 'test_normality', 'effect_size', 'write_to_h5group', 'effect_labels'):
        assert hasattr( FFi, name ), name
    ya  = y0 + 5.0 * A                                   # a large effect, so that post hoc is permitted
    Fi  = spm1d.stats.anova1( ya, A, cov_model='iid' ).inference( 0.05 )
    assert Fi.h0reject
    _check( Fi.posthoc(), 'SPMPostHocList' )
    Ti  = spm1d.stats.hotellings( rng.normal( size=(12, 3) ) + 5.0 ).inference( 0.05 )
    assert Ti.h0reject
    _check( Ti.posthoc(), 'SPMPostHocListMV' )


def test_round_trips_keep_the_classes(tmp_path):
    ti = spm1d.stats.ttest( y1 ).inference( 0.05, roi=np.arange( 41 ) > 10 )
    f  = tmp_path / 'ti.h5'
    spm1d.io.save( str( f ), ti )
    back = spm1d.io.load( str( f ) )
    assert type( back ) is SPMi1D and back == ti
    FFi  = spm1d.stats.anova2( y1, A, B, cov_model='iid' ).inference( 0.05 )
    spm1d.io.save( str( tmp_path / 'ffi.h5' ), FFi )
    backl = spm1d.io.load( str( tmp_path / 'ffi.h5' ) )
    assert type( backl ) is SPMiList and all( a == b for a, b in zip( backl, FFi ) )
