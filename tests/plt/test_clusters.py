'''
Cluster bars and patches:  spm1d.plot.plot_cluster_bars / plot_cluster_patches,
the with_bars option of plot_spmi, and plot_cluster_barh / SPMi.plot_barh.
'''

import warnings
import numpy as np
import pytest
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.patches import Polygon

import spm1d
from spm1d import rng, stats


Q    = 101
q    = np.arange( Q )
bump = 2.0 * np.exp( -0.5 * ((q - 55) / 12.0)**2 )


@pytest.fixture(scope='module')
def ti():
    y, A = rng.anova1( nlevels=2, nsubj=12, Q=Q, fwhm=20, mu=[0 * q, bump], sd=1, seed=3 )
    return stats.ttest2( y[A == 0], y[A == 1] ).inference( 0.05 )


@pytest.fixture(scope='module')
def phi():
    y, A = rng.anova1( nlevels=3, nsubj=12, Q=Q, fwhm=20, mu=[0 * q, 0 * q, bump], sd=1, seed=0 )
    Fi   = stats.anova1( y, A, cov_model='iid' ).inference( 0.05 )
    return Fi.posthoc( correction='bonf' )


def _bars(ax):
    return [ c for c in ax.collections if isinstance(c, PolyCollection) ]


def test_a_cluster_has_a_broken_barh_segment(ti):
    for c in ti.clusters:
        x0, w = c._bbar
        assert x0 == c.endpoints[0] and np.isclose( x0 + w, c.endpoints[1] )


def test_bars_are_drawn_for_each_cluster(ti):
    fig, ax = plt.subplots()
    out = spm1d.plot.plot_cluster_bars( ti, ax=ax )
    assert out is ax
    assert len( _bars(ax) ) == 1                       # one collection per result
    assert len( _bars(ax)[0].get_paths() ) == ti.nclusters
    assert not ax.spines['top'].get_visible()
    plt.close( fig )


def test_one_row_per_list_element_with_labels(phi):
    fig, ax = plt.subplots()
    phi.plot_cluster_bars( ax=ax, pvalues=True )
    rows_with_clusters = sum( 1 for s in phi if s.nclusters > 0 )
    assert len( _bars(ax) ) == rows_with_clusters
    assert [ t.get_text() for t in ax.get_yticklabels() ] == list( phi.labels )
    texts = [ t.get_text() for t in ax.texts ]
    assert len( texts ) == sum( s.nclusters for s in phi )
    assert all( t.startswith('p ') for t in texts )
    plt.close( fig )


def test_colours_per_row(phi):
    fig, ax = plt.subplots()
    phi.plot_cluster_bars( ax=ax, color=['C0', 'C1', 'C2'] )
    cols = [ tuple(b.get_facecolor()[0])  for b in _bars(ax) ]
    assert len( set(cols) ) == len( cols )             # each drawn row has its own color
    plt.close( fig )


def test_patches_span_the_clusters(ti):
    fig, ax = plt.subplots()
    ax.plot( bump )
    out = spm1d.plot.plot_cluster_patches( ti, ax=ax, color='g' )
    assert len( out ) == 1 and len( out[0] ) == ti.nclusters
    for p, c in zip( out[0], ti.clusters ):
        x0, x1 = p.get_x(), p.get_x() + p.get_width()          # axvspan returns a Rectangle
        assert np.isclose( x0, c.endpoints[0] ) and np.isclose( x1, c.endpoints[1] )
    plt.close( fig )


def test_with_bars_on_the_same_axes_adds_no_axes(ti):
    fig, ax = plt.subplots()
    out = ti.plot( ax=ax, with_bars=True )
    assert out is None and len( fig.axes ) == 1
    assert len( _bars(ax) ) >= 1
    plt.close( fig )


@pytest.mark.parametrize('loc', ['below', 'above'])
def test_with_bars_exploded_returns_the_bar_axes(ti, loc):
    fig, ax = plt.subplots()
    bax = ti.plot( ax=ax, with_bars=True, bar_ax_loc=loc, bar_pvalues=True )
    assert bax is not None and bax is not ax and len( fig.axes ) == 2
    assert bax.get_shared_x_axes().joined( ax, bax )
    assert len( _bars(bax)[0].get_paths() ) == ti.nclusters
    plt.close( fig )


def test_a_bad_location_is_refused(ti):
    fig, ax = plt.subplots()
    with pytest.raises(ValueError, match='bar_ax_loc'):
        ti.plot( ax=ax, with_bars=True, bar_ax_loc='left' )
    plt.close( fig )


@pytest.mark.parametrize('loc', ['below', 'above'])
def test_plot_barh_attaches_bars_to_any_axes(ti, loc):
    fig, ax = plt.subplots()
    ax.plot( q, bump )
    bax = ti.plot_barh( ax=ax, loc=loc, pvalues=True )
    assert bax is not ax and len( fig.axes ) == 2
    assert bax.get_shared_x_axes().joined( ax, bax )
    assert len( _bars(bax)[0].get_paths() ) == ti.nclusters
    plt.close( fig )


def test_plot_barh_inside_adds_no_axes(ti):
    fig, ax = plt.subplots()
    assert ti.plot_barh( ax=ax ) is None and len( fig.axes ) == 1
    assert len( _bars(ax) ) >= 1
    plt.close( fig )


def test_plot_barh_refuses_a_bad_location(ti):
    fig, ax = plt.subplots()
    with pytest.raises(ValueError, match='loc'):
        ti.plot_barh( ax=ax, loc='left' )
    plt.close( fig )


def test_raw_and_0d_results_are_refused():
    y, A = rng.anova1( nlevels=2, nsubj=8, Q=Q, fwhm=20, seed=0 )
    t    = stats.ttest2( y[A == 0], y[A == 1] )
    from spm1d.exceptions import SPM1DTypeError, SPM1DNotImplementedError
    with pytest.raises(SPM1DTypeError, match='inference result'):
        spm1d.plot.plot_cluster_bars( t )
    t0i  = stats.ttest2( y[A == 0, 50], y[A == 1, 50] ).inference( 0.05 )
    with pytest.raises(SPM1DNotImplementedError, match='0D'):
        spm1d.plot.plot_cluster_bars( t0i )


def test_a_null_result_draws_nothing_but_still_tidies():
    y, A = rng.anova1( nlevels=2, nsubj=8, Q=Q, fwhm=20, seed=7 )
    ti   = stats.ttest2( y[A == 0], y[A == 1] ).inference( 0.05 )
    assert not ti.h0reject
    fig, ax = plt.subplots()
    spm1d.plot.plot_cluster_bars( ti, ax=ax )
    assert len( _bars(ax) ) == 0 and ax.get_yticks().size == 0
    plt.close( fig )


def _halves(ax):
    return [ c for c in ax.collections if isinstance(c, PolyCollection) ]


def test_colorsplit_draws_two_halves_per_cluster(phi):
    fig, ax = plt.subplots()
    out = phi.plot_cluster_bars_colorsplit( ax=ax, colors={'A0': 'C0', 'A1': 'C1', 'A2': 'C2'} )
    assert out is ax
    assert len( _halves(ax) ) == 2 * sum( s.nclusters for s in phi )
    plt.close( fig )


def test_colorsplit_top_half_is_the_larger_group(phi):
    from matplotlib.colors import to_rgba
    colors   = {'A0': 'C0', 'A1': 'C1', 'A2': 'C2'}
    fig, ax  = plt.subplots()
    phi.plot_cluster_bars_colorsplit( ax=ax, colors=colors )
    halves   = iter( _halves(ax) )
    for label, s in zip( phi.labels, phi ):
        g0, g1 = label.split( ' - ' )
        for c in s.clusters:
            top, bot = next( halves ), next( halves )
            larger   = g0 if c.sign > 0 else g1
            assert tuple( top.get_facecolor()[0] ) == to_rgba( colors[larger] )
            assert top.get_paths()[0].vertices[:, 1].min() >= bot.get_paths()[0].vertices[:, 1].max() - 1e-9
    plt.close( fig )


def test_colorsplit_csign_false_keeps_label_order(phi):
    from matplotlib.colors import to_rgba
    colors   = {'A0': 'C0', 'A1': 'C1', 'A2': 'C2'}
    for kw in ( dict(csign=False), dict(color_order_by_effect_sign=False) ):
        fig, ax = plt.subplots()
        phi.plot_cluster_bars_colorsplit( ax=ax, colors=colors, **kw )
        halves  = iter( _halves(ax) )
        for label, s in zip( phi.labels, phi ):
            g0, g1 = label.split( ' - ' )
            for c in s.clusters:
                top, bot = next( halves ), next( halves )
                assert tuple( top.get_facecolor()[0] ) == to_rgba( colors[g0] )
        plt.close( fig )


def test_colorsplit_height(phi):
    fig, ax = plt.subplots()
    phi.plot_cluster_bars_colorsplit( ax=ax, height=0.8 )
    top, bot = _halves(ax)[:2]
    ytop     = top.get_paths()[0].vertices[:, 1]
    ybot     = bot.get_paths()[0].vertices[:, 1]
    assert np.isclose( ytop.max() - ybot.min(), 0.8 )
    plt.close( fig )


def test_colorsplit_needs_comparison_labels(ti, phi):
    with pytest.raises( spm1d.exceptions.SPM1DError ):
        spm1d.plot.plot_cluster_bars_colorsplit( ti )
    with pytest.raises( spm1d.exceptions.SPM1DError ):
        spm1d.plot.plot_cluster_bars_colorsplit( phi, colors={'A0': 'C0'} )
