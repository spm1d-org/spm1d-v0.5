'''
spm1d.util.isequal.
'''

import numpy as np
import pytest

import spm1d
from spm1d.util import isequal


class _A:
    def __init__(self, **kwargs):
        self.__dict__.update( kwargs )


class _B(_A):
    pass


def test_equal_objects():
    a = _A( name='t', df=(1, 9), z=np.arange(5.0), roi=None )
    b = _A( name='t', df=(1, 9), z=np.arange(5.0), roi=None )
    assert isequal( a, b, ['name', 'df', 'z', 'roi'] )


def test_different_types_are_unequal():
    assert not isequal( _A(x=1), _B(x=1), ['x'] )


@pytest.mark.parametrize('x0, x1', [
    ('t', 'F'),
    ((1, 9), (1, 8)),
    (np.arange(5.0), np.arange(5.0) + 1e-9),
    (np.arange(5.0), np.arange(6.0)),
    (None, 0),
])
def test_exact_attribute_difference(x0, x1):
    assert not isequal( _A(x=x0), _A(x=x1), ['x'] )


def test_approximate_comparison_tolerates_rounding():
    a = _A( z=np.arange(1.0, 6.0), fwhm=20.0 )
    b = _A( z=np.arange(1.0, 6.0) * (1 + 1e-9), fwhm=20.0 * (1 + 1e-9) )
    assert not isequal( a, b, ['z'] )
    assert not isequal( a, b, ['fwhm'] )
    assert isequal( a, b, [], ['z', 'fwhm'] )


def test_approximate_comparison_detects_real_difference():
    a = _A( z=np.arange(1.0, 6.0) )
    b = _A( z=np.arange(1.0, 6.0) * (1 + 1e-3) )
    assert not isequal( a, b, [], ['z'] )


def test_masked_arrays_compare_masks():
    z  = np.arange(5.0)
    a  = _A( z=np.ma.masked_array(z, mask=[0, 0, 1, 0, 0]) )
    b  = _A( z=np.ma.masked_array(z, mask=[0, 0, 1, 0, 0]) )
    c  = _A( z=np.ma.masked_array(z, mask=[0, 1, 0, 0, 0]) )
    assert isequal( a, b, ['z'] )
    assert not isequal( a, c, ['z'] )


def test_verbose_names_first_unequal_attribute(capsys):
    a = _A( x=1, y=2, z=3 )
    b = _A( x=1, y=0, z=0 )
    assert not isequal( a, b, ['x', 'y', 'z'], verbose=True )
    assert capsys.readouterr().out == 'unequal y values\n'
    assert not isequal( a, b, ['x', 'y', 'z'] )
    assert capsys.readouterr().out == ''


def test_spm_objects():
    np.random.seed(0)
    y  = np.random.randn( 10, 101 )
    t0 = spm1d.stats.ttest( y, 0 )
    t1 = spm1d.stats.ttest( y, 0 )
    t2 = spm1d.stats.ttest( y + 1, 0 )
    assert isequal( t0, t1, ['STAT', 'df'], ['z'] )
    assert not isequal( t0, t2, ['STAT', 'df'], ['z'] )
