'''
Circular fields (circular=True) for every 1D inference method.
'''
import numpy as np
import pytest
import rft1d
import spm1d


def _field_with_a_cluster_across_the_boundary(seed=3):
    q    = np.arange( 101 )
    bump = 3.0 * ( np.exp( -0.5 * (q / 4.0)**2 ) + np.exp( -0.5 * ((q - 100) / 4.0)**2 ) )
    y    = rft1d.randn1d( 12, 101, 10.0, pad=True ) + bump
    return y


@pytest.mark.parametrize( 'method', ['rft', 'bonf', 'uncorr', 'fdr', 'perm'] )
def test_every_method_accepts_circular(method):
    y   = _field_with_a_cluster_across_the_boundary()
    kw  = dict( nperm=-1 ) if method == 'perm' else {}          # all 4096 sign flips, so the two runs agree
    spm = spm1d.stats.ttest( y, 0 )
    a   = spm.inference( 0.05, method=method, circular=False, **kw )
    b   = spm.inference( 0.05, method=method, circular=True,  **kw )
    assert float( a.zc ) == pytest.approx( float( b.zc ) )
    if a.nclusters >= 2:
        assert b.nclusters == a.nclusters - 1
        assert any( getattr( c, 'iswrapped', False ) for c in b.clusters )
