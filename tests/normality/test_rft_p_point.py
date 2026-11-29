'''
Point-level p values of the 1D normality test.
'''

import warnings
import numpy as np
import pytest
import spm1d
from spm1d.exceptions import SPM1DUserWarning
from spm1d._settings import settings
from spm1d.stats._diag.ec import sf


def _ni():
    yA, yB = spm1d.rng.ttest2( nsubj=(8, 10), Q=101, fwhm=20, seed=3 )
    return spm1d.stats.ttest2( yA, yB ).test_normality()


def test_p_point_not_stored():
    ni = _ni()
    assert ni._iresults.p_point is None
    assert 'p_point      : None' in str( ni )
    assert ni.p_zmax == pytest.approx( sf( float(ni.z.max()), ni.design.J, ni.resels ) )


def test_p_point_on_request():
    ni = _ni()
    settings.enable_warnings( True )
    settings._warned.clear()
    with warnings.catch_warnings( record=True ) as w:
        warnings.simplefilter( 'always' )
        p = ni.p_point
    assert any( issubclass( x.category, SPM1DUserWarning ) for x in w )
    assert p.shape == ni.z.shape
    expected = [ sf( float(v), ni.design.J, ni.resels )  for v in ni.z ]
    assert np.allclose( p, expected )
    assert p.min() == pytest.approx( ni.p_zmax )
