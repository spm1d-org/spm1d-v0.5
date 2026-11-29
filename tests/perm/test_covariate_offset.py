'''
Permutation statistics for a covariate with a large offset.
'''

import numpy as np
import pytest
import spm1d
from spm1d.prob._perm.calculators import CalculatorRegress0D, CalculatorRegress1D, CalculatorCCA0D


@pytest.fixture(scope='module')
def data():
    rng = np.random.default_rng( 1 )
    J, Q = 20, 51
    t    = np.arange( J, dtype=float )
    return dict( t=t,
                 y0=rng.standard_normal( J ) + 0.3 * t,
                 y1=rng.standard_normal( (J, Q) ) + 0.3 * t[:, None],
                 Y0=rng.standard_normal( (J, 3) ) + 0.2 * t[:, None] )


@pytest.mark.parametrize( 'offset', [0.0, 1e6, 1e9, 1e14] )
def test_regress_calculator_matches_the_parametric_statistic(data, offset):
    x   = offset + data['t']
    ref = spm1d.stats.regress( data['y0'], data['t'] ).z
    assert CalculatorRegress0D( x ).get_test_stat( data['y0'] ) == pytest.approx( ref, rel=1e-9 )
    ref1 = spm1d.stats.regress( data['y1'], data['t'] ).z
    assert CalculatorRegress1D( x ).get_test_stat( data['y1'] ) == pytest.approx( ref1, rel=1e-6 )


@pytest.mark.parametrize( 'offset', [0.0, 1e9, 1e14] )
def test_cca_calculator_matches_the_parametric_statistic(data, offset):
    x   = offset + data['t']
    ref = spm1d.stats.cca( data['Y0'], data['t'] ).z
    assert CalculatorCCA0D( x ).get_test_stat( data['Y0'] ) == pytest.approx( ref, rel=1e-9 )


def test_permutation_inference_is_offset_invariant(data):
    y, t = data['y0'], data['t']
    out  = []
    for offset in (0.0, 1e9):
        np.random.seed( 0 )
        out.append( spm1d.stats.regress( y, offset + t ).inference( 0.05, method='perm', nperm=300 ) )
    assert out[0].z  == pytest.approx( out[1].z )
    assert out[0].zc == pytest.approx( out[1].zc )
    assert out[0].p  == pytest.approx( out[1].p )


def test_glm_accepts_a_plain_list_as_one_contrast(data):
    X   = np.column_stack( [np.ones(data['t'].size), data['t']] )
    ref = spm1d.stats.regress( data['y0'], data['t'] ).z
    assert spm1d.stats.glm( data['y0'], X, [0, 1] ).z == pytest.approx( ref )
    FF  = spm1d.stats.glm( data['y0'], X, [[0, 1], [1, 0]] )
    assert len( FF ) == 2
