'''
Permutation defaults.
'''

import numpy as np
import pytest
import spm1d
from spm1d.prob._perm.permuters import get_permuter


@pytest.fixture
def rng():
    return np.random.default_rng( 3 )


def _T2(y):
    m = y.mean( axis=0 )
    return float( y.shape[0] * m @ np.linalg.solve( np.cov(y.T), m ) )


def test_hotellings_permuters_flip_whole_responses(rng):
    J, Q, I = 10, 21, 3
    y0 = rng.standard_normal( (J, I) )
    y1 = rng.standard_normal( (J, Q, I) )
    p0 = get_permuter( 'hotellings', 0 )( y0 )
    p1 = get_permuter( 'hotellings', 1 )( y1 )
    for p in (p0, p1):
        assert p.N == J and p.nPermTotal == 2**(J-1) and p.labels0.size == J
    labels = np.zeros( J, dtype=int );  labels[0] = 1          # negate response 0 as a whole
    s      = np.ones( (J, 1) );  s[0] = -1
    assert p0.get_test_stat( labels ) == pytest.approx( _T2( s * y0 ) )
    z1     = p1.get_test_stat( labels )
    assert z1.shape == (Q,)
    assert z1[5] == pytest.approx( _T2( s * y1[:, 5, :] ), rel=1e-6 )


def test_exhaustive_paired_hotellings_with_a_region_completes(rng):
    ya, yb = rng.standard_normal( (10, 51, 3) ), rng.standard_normal( (10, 51, 3) )
    roi    = np.zeros( 51, dtype=bool );  roi[10:40] = True
    ti     = spm1d.stats.hotellings_paired( ya, yb ).inference( 0.05, method='perm', nperm=-1, roi=roi )
    assert ti._iresults.extras['nuperm'] == 512
    assert 'all (512)' in repr( ti )
    assert np.ma.is_masked( ti.z ) and ti.roi.sum() == 30


def test_list_permutation_has_a_default_nperm_and_prints(rng):
    A, B = np.repeat( [0, 1, 2], 4 ), np.tile( [0, 1], 6 )
    y    = rng.standard_normal( (12, 31) )
    FFi  = spm1d.stats.anova2( y, A, B, cov_model='iid' ).inference( 0.05, method='perm' )
    assert FFi[0]._iresults.extras['nperm'] == 10000
    assert all( f._iresults.dirn == 1  for f in FFi )
    assert 'zmax' in repr( FFi[0] )
    FFi0 = spm1d.stats.anova2( y[:, 0], A, B, cov_model='iid' ).inference( 0.05, method='perm', nperm=200 )
    assert all( f._iresults.dirn == 1  for f in FFi0 )
    fi   = spm1d.stats.anova1( y, A, cov_model='iid' ).inference( 0.05, method='perm', nperm=200 )
    assert fi._iresults.dirn == 1


def test_list_permutation_honors_the_region(rng):
    A, B = np.repeat( [0, 1, 2], 4 ), np.tile( [0, 1], 6 )
    y    = rng.standard_normal( (12, 51) )
    y[:4, 15:30] += 3
    roi  = np.zeros( 51, dtype=bool );  roi[10:40] = True
    FF   = spm1d.stats.anova2( y, A, B, cov_model='iid' )
    FFi  = FF.inference( 0.05, method='perm', nperm=300, roi=roi )
    for f, fi in zip( FF, FFi ):
        assert np.ma.is_masked( fi.z ) and fi.roi.sum() == 30
        assert fi._sm.fwhm != pytest.approx( f._sm.fwhm )          # region-local smoothness
        assert fi._iargs.kwargs['roi'] is not None
    p    = get_permuter( 'anova2', 1 )( y, A, B, roi=roi )
    z    = p.get_test_stat( p.labels0 )
    assert all( (np.ma.filled(zz, 0)[~roi] == 0).all()  for zz in z )
    with pytest.raises( ValueError, match='excludes every node' ):
        FF.inference( 0.05, method='perm', nperm=300, roi=np.zeros(51, dtype=bool) )
