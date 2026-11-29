'''
The Kiebel et al. (1999) FWHM estimator.
'''

import numpy as np
import pytest
import rft1d
from spm1d.geom._smoothness import estimate_fwhm, _estimate_fwhm_kiebel1999
from spm1d.exceptions import SPM1DError


def _direct(r, nu):
    S   = r / np.sqrt( (r**2).sum( axis=0 ) )
    dS  = ( S[:, 2:] - S[:, :-2] ) / 2
    lam = ( dS**2 ).sum( axis=0 ).mean() * (nu - 2) / (nu - 1)
    return np.sqrt( 4 * np.log( 2 ) / lam )


def test_matches_transcription():
    np.random.seed( 0 )
    y = rft1d.random.Generator1D( 8, 101, 12.0 ).generate_sample()
    r = y - y.mean( axis=0 )
    assert estimate_fwhm( r, 'kiebel1999' ) == pytest.approx( _direct( r, 7 ) )
    assert estimate_fwhm( r, 'kiebel1999', df=5 ) == pytest.approx( _direct( r, 5 ) )
    assert _estimate_fwhm_kiebel1999( r ) == pytest.approx( _direct( r, 7 ) )


def test_df_too_small_refused():
    r = np.random.default_rng( 0 ).standard_normal( (3, 50) )
    with pytest.raises( SPM1DError ):
        estimate_fwhm( r, 'kiebel1999' )          # nu = 2


def test_unknown_method_message_names_it():
    r = np.random.default_rng( 0 ).standard_normal( (8, 50) )
    with pytest.raises( SPM1DError, match='kiebel1999' ):
        estimate_fwhm( r, 'nosuchmethod' )


def test_agreement_with_default_at_large_df():
    np.random.seed( 1 )
    g80, g5 = rft1d.random.Generator1D( 80, 101, 10.0 ), rft1d.random.Generator1D( 5, 101, 10.0 )
    big, small = [], []
    for i in range( 100 ):
        r = g80.generate_sample();  r = r - r.mean( axis=0 );  big.append( (estimate_fwhm( r ), estimate_fwhm( r, 'kiebel1999' )) )
        r = g5.generate_sample();   r = r - r.mean( axis=0 );  small.append( (estimate_fwhm( r ), estimate_fwhm( r, 'kiebel1999' )) )
    big, small = np.mean( big, axis=0 ), np.mean( small, axis=0 )
    assert abs( big[1] - big[0] ) < 0.3
    assert small[1] > small[0] + 0.3
