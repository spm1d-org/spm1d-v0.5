'''
spm1d.prob.p_corrected_dirn.
'''

import numpy as np
import pytest

import spm1d


@pytest.mark.parametrize('p, expected', [ (0.03, 0.06), (0.5, 1.0), (0.8, 1.0), (0.0, 0.0) ])
def test_two_tailed_float(p, expected):
    pc = spm1d.prob.p_corrected_dirn( p, 0 )
    assert isinstance( pc, float )
    assert pc == pytest.approx( expected )


@pytest.mark.parametrize('dirn', [1, -1])
@pytest.mark.parametrize('p', [0.03, 0.5, 0.8])
def test_one_tailed_float(p, dirn):
    assert spm1d.prob.p_corrected_dirn( p, dirn ) == p


def test_two_tailed_array():
    p  = np.array( [0.0, 0.03, 0.5, 0.8] )
    pc = spm1d.prob.p_corrected_dirn( p, 0 )
    assert np.allclose( pc, [0.0, 0.06, 1.0, 1.0] )
    assert np.allclose( p, [0.0, 0.03, 0.5, 0.8] )   # input unchanged


@pytest.mark.parametrize('dirn', [1, -1])
def test_one_tailed_array(dirn):
    p  = np.array( [0.0, 0.03, 0.5, 0.8] )
    assert np.array_equal( spm1d.prob.p_corrected_dirn( p, dirn ), p )
