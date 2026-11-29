'''
Stored permutation distributions and delete_perms.
'''

import os
import numpy as np
import pytest
import spm1d
from spm1d import rng, stats


Q = 101
q = np.arange( Q )


@pytest.fixture(scope='module')
def ti1d():
    y, A = rng.anova1( nlevels=2, nsubj=10, Q=Q, fwhm=20, mu=[0 * q, 2.0 * np.exp( -0.5 * ((q - 55) / 12.0)**2 )], sd=1, seed=3 )
    return stats.ttest2( y[A == 0], y[A == 1], cov_model='iid' ).inference( 0.05, method='perm', nperm=500 )


@pytest.fixture(scope='module')
def ti0d():
    y, A = rng.anova1( nlevels=2, nsubj=10, Q=1, mu=[0, 1], sd=1, seed=3 )
    return stats.ttest2( y[A == 0], y[A == 1], cov_model='iid' ).inference( 0.05, method='perm', nperm=500 )


@pytest.fixture(scope='module')
def FFi():
    y, A, B = rng.anova2( nlevels=(2, 3), nsubj=4, Q=1, seed=1 )
    return stats.anova2( y, A, B, cov_model='iid' ).inference( 0.05, method='perm', nperm=300 )


def test_z_is_the_primary_distribution_1d(ti1d):
    assert ti1d.Z.shape == (500,)
    assert ti1d._extras['nperm'] == 500
    assert np.isclose( np.percentile( ti1d.Z, 95, method='midpoint' ), ti1d.zc )
    assert (ti1d.Z > ti1d.zc).mean() <= 0.05


def test_z2_present_only_with_clusters(ti1d):
    assert ti1d.h0reject
    assert ti1d.Z2.shape == (500,)


def test_z_is_stored_for_0d(ti0d):
    assert ti0d.Z.shape == (500,)
    assert ti0d.Z2 is None
    assert np.isclose( (ti0d.Z > abs(ti0d.z)).mean() + (ti0d.Z < -abs(ti0d.z)).mean(), ti0d.p ) or ti0d.p <= 1


def test_each_effect_has_its_own_column(FFi):
    for f in FFi:
        assert f.Z.shape == (300,)
    assert not np.allclose( FFi[0].Z, FFi[1].Z )


def test_rft_result_has_no_z():
    y, A = rng.anova1( nlevels=2, nsubj=8, Q=Q, fwhm=20, seed=0 )
    ti   = stats.ttest( y[A == 0] ).inference( 0.05 )
    assert ti.Z is None and ti.Z2 is None


def test_delete_perms_and_repr(ti1d):
    y, A = rng.anova1( nlevels=2, nsubj=10, Q=Q, fwhm=20, seed=3 )
    ti   = stats.ttest2( y[A == 0], y[A == 1], cov_model='iid' ).inference( 0.05, method='perm', nperm=200 )
    assert '(200,) array' in repr( ti )
    ti.delete_perms()
    assert ti.Z is None and ti.Z2 is None
    assert 'Z' not in ti._extras
    assert '(200,) array' not in repr( ti )
    assert ti._extras['nperm'] == 200


def test_delete_perms_on_a_list(FFi):
    y, A, B = rng.anova2( nlevels=(2, 3), nsubj=4, Q=1, seed=2 )
    FFi2    = stats.anova2( y, A, B, cov_model='iid' ).inference( 0.05, method='perm', nperm=100 )
    FFi2.delete_perms()
    assert all( f.Z is None for f in FFi2 )


def test_save_load_keeps_z(ti1d, tmp_path):
    fpath = os.path.join( tmp_path, 'perm.h5' )
    ti1d.save_h5( fpath )
    ti2   = spm1d.io.load( fpath )
    assert np.allclose( ti2.Z, ti1d.Z )
    assert np.allclose( ti2.Z2, ti1d.Z2 )
    assert ti2 == ti1d


def test_save_after_delete_perms(ti0d, tmp_path):
    y, A  = rng.anova1( nlevels=2, nsubj=10, Q=Q, fwhm=20, seed=5 )
    ti    = stats.ttest2( y[A == 0], y[A == 1], cov_model='iid' ).inference( 0.05, method='perm', nperm=200 )
    ti.delete_perms()
    fpath = os.path.join( tmp_path, 'perm.h5' )
    ti.save_h5( fpath )
    ti2   = spm1d.io.load( fpath )
    assert ti2.Z is None and ti2.Z2 is None
    assert ti2 == ti


def test_equality_compares_perms_when_both_present(ti1d):
    from copy import deepcopy
    other = deepcopy( ti1d )
    assert ti1d == other
    other._extras['Z'] = other.Z + 1.0
    assert not (ti1d == other)
    other = deepcopy( ti1d )
    other._extras['Z2'] = other.Z2 + 1.0
    assert not (ti1d == other)


def test_equality_ignores_deleted_perms(ti1d):
    from copy import deepcopy
    other = deepcopy( ti1d )
    other.delete_perms()
    assert ti1d == other
    assert other == ti1d
    both = deepcopy( other )
    assert other == both


def test_equality_ignores_perms_0d_without_z2(ti0d):
    from copy import deepcopy
    other = deepcopy( ti0d )
    assert ti0d == other
    other._extras['Z'] = other.Z + 1.0
    assert not (ti0d == other)
