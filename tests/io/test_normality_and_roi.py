
'''
Saving and loading normality results and results with a region of interest.
'''

import os
import numpy as np
import pytest
import spm1d


@pytest.fixture
def path(tmp_path):
    return os.path.join( str( tmp_path ), 'result.h5' )


def _roundtrip(path, obj):
    spm1d.io.save( path, obj )
    return spm1d.io.load( path )


def _t2():
    yA, yB = spm1d.rng.ttest2( nsubj=(10, 12), Q=101, fwhm=20, seed=7 )
    return spm1d.stats.ttest2( yA, yB, cov_model='iid' )


def test_normality_1d(path):
    ni = _t2().test_normality()
    nl = _roundtrip( path, ni )
    assert nl == ni
    assert nl.p_zmax == ni.p_zmax
    assert nl._sm.fwhm == ni._sm.fwhm
    assert getattr( nl, '_isnormality', False )
    assert np.allclose( nl.skewness, ni.skewness )


def test_normality_1d_pre_inference(path):
    n0 = spm1d.stats._diag.normality.residuals( _t2().residuals )
    assert _roundtrip( path, n0 ) == n0


def test_normality_0d(path):
    z  = spm1d.stats.ttest( np.random.default_rng( 0 ).standard_normal( 20 ) ).test_normality()
    zl = _roundtrip( path, z )
    assert zl == z
    assert zl.p == z.p


def test_normality_large(path):
    n0 = spm1d.stats._diag.normality.residuals( np.random.default_rng( 1 ).standard_normal( (200, 1000) ) )
    assert _roundtrip( path, n0 ) == n0


@pytest.mark.parametrize( 'method', ['rft', 'perm', 'fdr', 'bonf', 'uncorr'] )
def test_roi_mask_restored(path, method):
    roi = np.arange( 101 ) < 60
    kw  = dict( nperm=200 ) if method == 'perm' else {}
    ti  = _t2().inference( 0.05, roi=roi, method=method, **kw )
    tl  = _roundtrip( path, ti )
    assert np.ma.is_masked( tl.z )
    assert np.array_equal( np.ma.getmaskarray( tl.z ), ~roi )
    assert tl == ti


def test_normality_roi(path):
    roi = np.arange( 101 ) < 60
    nr  = spm1d.stats._diag.normality.residuals( _t2().residuals ).inference( 0.05, roi=roi )
    nl  = _roundtrip( path, nr )
    assert np.array_equal( nl.roi, roi )
    assert nl == nr
