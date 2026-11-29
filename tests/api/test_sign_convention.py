'''
Sign convention: first argument minus second.
'''
import numpy as np
import pytest
import spm1d
import spm1d.stats.c
from spm1d import rng


def _pos(z):
    return bool( np.all( np.asarray(z) > 0 ) )


def _two(Q, seed=0):
    rs  = np.random.RandomState( seed )
    shp = (Q,) if Q else ()
    return rs.randn( 10, *shp ) + 2.0, rs.randn( 10, *shp )          # first > second everywhere


@pytest.mark.parametrize( 'Q', [None, 51] )
def test_two_sample_and_paired_t(Q):
    yA, yB = _two( Q )
    assert _pos( spm1d.stats.ttest2( yA, yB, cov_model='iid' ).z )
    assert _pos( spm1d.stats.ttest2( yA, yB ).z )
    assert _pos( spm1d.stats.ttest_paired( yA, yB ).z )
    assert not _pos( spm1d.stats.ttest2( yB, yA, cov_model='iid' ).z )
    assert spm1d.stats.ttest2( yA, yB, cov_model='iid' ).inference( 0.05, dirn=1 ).h0reject
    assert spm1d.stats.ttest2( yB, yA, cov_model='iid' ).inference( 0.05, dirn=-1 ).h0reject


@pytest.mark.parametrize( 'Q', [None, 51] )
def test_permutation_keeps_the_sign(Q):
    yA, yB = _two( Q )
    ti = spm1d.stats.ttest2( yA, yB, cov_model='iid' ).inference( 0.05, method='perm', nperm=300, dirn=1 )
    assert ti.h0reject and _pos( ti.z )
    ti = spm1d.stats.ttest_paired( yA, yB ).inference( 0.05, method='perm', nperm=300, dirn=1 )
    assert ti.h0reject and _pos( ti.z )


@pytest.mark.parametrize( 'Q', [None, 51] )
def test_uniform_wrappers_take_label_0_minus_label_1(Q):
    yA, yB = _two( Q )
    y = np.concatenate( [yB, yA] );  x = np.array( [1] * 10 + [0] * 10 )  # label 0 is the LARGER group, listed second
    assert _pos( spm1d.stats.c.ttest2( y, x, cov_model='iid' ).z )
    assert _pos( spm1d.stats.c.ttest_paired( y, x ).z )


def test_effect_size_sign():
    yA, yB = _two( None )
    assert _pos( spm1d.stats.ttest2( yA, yB, cov_model='iid' ).effect_size().z )


@pytest.mark.parametrize( 'Q', [None, 51] )
def test_multivariate_components_and_loadings(Q):
    rs  = np.random.RandomState( 1 )
    shp = (Q, 2) if Q else (2,)
    YA, YB = rs.randn( 10, *shp ) + 2.0, rs.randn( 10, *shp )
    ph = spm1d.stats.hotellings2( YA, YB ).inference( 0.05 ).posthoc()
    assert all( _pos( c.z ) for c in ph )
    assert _pos( np.asarray( ph.loadings ).sum( axis=-1 ) )           # the direction points from second to first
    ph = spm1d.stats.hotellings_paired( YA, YB ).inference( 0.05 ).posthoc()
    assert all( _pos( c.z ) for c in ph )
    Y = np.concatenate( [YA, YB, YB - 2.0] );  A = np.repeat( [0, 1, 2], 10 )
    sub = spm1d.stats.manova1( Y, A ).inference( 0.05 ).posthoc()['A0 - A1'].posthoc()
    assert all( _pos( c.z ) for c in sub )


@pytest.mark.parametrize( 'Q', [None, 51] )
def test_posthoc_labels_are_signed_first_minus_second(Q):
    yA, yB = _two( Q )
    y = np.concatenate( [yA, yB, yB - 2.0] );  A = np.repeat( [0, 1, 2], 10 )   # A0 > A1 > A2
    phi = spm1d.stats.anova1( y, A, cov_model='iid' ).inference( 0.05 ).posthoc()
    assert _pos( phi['A0 - A1'].z ) and _pos( phi['A1 - A2'].z ) and _pos( phi['A0 - A2'].z )
    kw = dict( Q=Q, fwhm=15 ) if Q else {}
    yy, A2, B2, S2 = rng.anova2onerm( nlevels=(2, 3), nsubj=8, mu=[[0, 1, 2], [0, 1, 2]], sd=0.3, seed=1, **kw )
    phb = spm1d.stats.anova2onerm( yy, A2, B2, S2, cov_model='iid' ).inference( 0.05 ).posthoc( 'B' )
    assert not _pos( phb['B0 - B1'].z ) and not _pos( phb['B1 - B2'].z )
