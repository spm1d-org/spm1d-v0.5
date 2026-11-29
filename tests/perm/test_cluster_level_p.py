'''
1D cluster-level permutation p values.
'''
import numpy as np
import pytest
import spm1d
from spm1d.geom import assemble_clusters


def _bump(Q, amp, c=55, w=12.0):
    q = np.arange( Q )
    return amp * np.exp( -0.5 * ((q - c) / w)**2 )


def _exhaustive_cluster_p(permuter, clusters, dirn):
    '''Cluster p values from the maximum cluster extent over every permuted field.'''
    zc   = permuter._zc_used
    mx   = []
    for z in permuter.ZZ:
        ext = [c.extent for c in assemble_clusters( z, zc, dirn=dirn )]
        mx.append( max(ext) if ext else 0 )
    mx = np.asarray( mx )
    return [ np.mean( mx > c.extent ) for c in clusters ]


def _run(spm, alpha, dirn):
    spmi = spm.inference( alpha, method='perm', nperm=-1, dirn=dirn )
    assert spmi.h0reject
    from spm1d.prob._perm.permuters import get_permuter
    from spm1d._results._base import perm_args
    P = get_permuter( spm._testname, 1 )( *perm_args(spm) )
    P.dirn = dirn
    P.build_pdf( -1 )
    P._zc_used = float( spmi.zc )
    return spmi, P


@pytest.mark.parametrize( 'dirn', [0, 1] )
def test_paired_cluster_p_is_the_exhaustive_maximum_metric_p(dirn):
    y, A = spm1d.rng.anova1( nlevels=2, nsubj=[8, 8], Q=101, fwhm=20, sd=1, seed=0 )
    y0, y1 = y[A == 0], y[A == 1] + _bump( 101, 2.6 )
    spm  = spm1d.stats.ttest_paired( y1, y0 )                       # 2**8 = 256 sign flips
    spmi, P = _run( spm, 0.05, dirn )
    p_ex = _exhaustive_cluster_p( P, spmi.clusters, dirn )
    assert len( spmi.clusters ) >= 1
    for c, pe in zip( spmi.clusters, p_ex ):
        assert c.p == pytest.approx( max( min(pe, 0.05), 1 / P.nperm_actual ) )


def test_two_sample_cluster_p_is_the_exhaustive_maximum_metric_p():
    y, A = spm1d.rng.anova1( nlevels=2, nsubj=[5, 5], Q=101, fwhm=20, sd=1, seed=1 )
    y0, y1 = y[A == 0], y[A == 1] + _bump( 101, 3.5 )
    spm  = spm1d.stats.ttest2( y1, y0, cov_model='iid' )            # C(10,5) = 252 relabellings
    spmi, P = _run( spm, 0.05, 0 )
    p_ex = _exhaustive_cluster_p( P, spmi.clusters, 0 )
    for c, pe in zip( spmi.clusters, p_ex ):
        assert c.p == pytest.approx( max( min(pe, 0.05), 1 / P.nperm_actual ) )


def test_two_tailed_p_is_not_doubled():
    y, A = spm1d.rng.anova1( nlevels=2, nsubj=[8, 8], Q=101, fwhm=20, sd=1, seed=2 )
    y0, y1 = y[A == 0], y[A == 1] + _bump( 101, 2.6 )
    spm  = spm1d.stats.ttest_paired( y1, y0 )
    p2   = spm.inference( 0.05, method='perm', nperm=-1, dirn=0 ).clusters[0].p
    p1   = spm.inference( 0.05, method='perm', nperm=-1, dirn=1 ).clusters[0].p
    assert p2 <= 2 * p1 * 1.0001
    assert p2 >= p1 * 0.999


def test_setlevel_uses_minimum_and_count():
    y, A = spm1d.rng.anova1( nlevels=2, nsubj=[8, 8], Q=101, fwhm=20, sd=1, seed=3 )
    y0, y1 = y[A == 0], y[A == 1] + _bump( 101, 2.6 )
    spmi = spm1d.stats.ttest_paired( y1, y0 ).inference( 0.05, method='perm', nperm=-1 )
    assert 1 / 256 <= spmi.p_set <= 0.05
