
'''
Resel counts and thresholds for broken fields agree with rft1d.
'''

import numpy as np
import pytest
import rft1d
import spm1d


ALPHA = 0.05


def _nodes(gaps):
    nodes = np.ones( 101, bool )
    for i0, i1 in gaps:
        nodes[i0:i1] = False
    return nodes


def _check(ti, nodes, isf):
    expected = rft1d.geom.resel_counts( ~nodes, ti.fwhm, element_based=False )
    assert ti._sm.resels[0] == expected[0]
    assert ti._sm.resels[1] == pytest.approx( expected[1] )
    assert ti.zc == pytest.approx( isf( ti.fwhm ) )


def test_t():
    nodes, fwhm, J = _nodes( [(10, 25), (50, 75)] ), 11.5, 12
    y  = rft1d.random.Generator1D( J, 101, fwhm ).generate_sample()
    ti = spm1d.stats.ttest( y, 0 ).inference( ALPHA, roi=nodes, dirn=1 )
    _check( ti, nodes, lambda w: rft1d.t.isf( ALPHA, J - 1, nodes, w ) )


def test_F():
    nodes, fwhm, n = _nodes( [(10, 25), (60, 85)] ), 8.0, (9, 8, 9)
    A  = np.repeat( [0, 1, 2], n )
    y  = rft1d.random.Generator1D( sum( n ), 101, fwhm ).generate_sample()
    ti = spm1d.stats.anova1( y, A, cov_model='iid' ).inference( ALPHA, roi=nodes )
    _check( ti, nodes, lambda w: rft1d.f.isf( ALPHA, (2, sum( n ) - 3), nodes, w ) )


def test_T2():
    nodes, fwhm, J, I = _nodes( [(10, 30), (60, 85)] ), 12.0, 25, 2
    y  = rft1d.random.GeneratorMulti1D( J, 101, I, fwhm, np.eye( I ) ).generate_sample()
    ti = spm1d.stats.hotellings( y, 0 ).inference( ALPHA, roi=nodes )
    _check( ti, nodes, lambda w: rft1d.T2.isf( ALPHA, (I, J - 1), nodes, w ) )


def test_cca():
    nodes, fwhm, J, I = _nodes( [(10, 30), (60, 85)] ), 12.0, 25, 2
    y  = rft1d.random.GeneratorMulti1D( J, 101, I, fwhm, np.eye( I ) ).generate_sample()
    x  = np.linspace( 0, 1, J )
    ti = spm1d.stats.cca( y, x ).inference( ALPHA, roi=nodes )
    _check( ti, nodes, lambda w: rft1d.f.isf( ALPHA, (I, J - 1 - I), nodes, w ) )
