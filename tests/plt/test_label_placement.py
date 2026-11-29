'''
Label placement:  spm1d.plot.plot_spmi_threshold_label and plot_spmi_p_values.
'''

import numpy as np
import pytest
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt

import rft1d
from spm1d import stats


Q = 101
q = np.arange( Q )


def _ti(true_effect, seed=0):
    np.random.seed( seed )
    y = true_effect + rft1d.randn1d( 10, Q, 20 )
    return stats.ttest( y ).inference( 0.05 )


def _label_crosses_curve(ax, h, ti):
    fig = ax.figure
    r   = fig.canvas.get_renderer()
    bb  = h.get_window_extent( r )
    (x0, y0), (x1, y1) = ax.transData.inverted().transform( [[bb.x0, bb.y0], [bb.x1, bb.y1]] )
    zz  = ti.z[ (q >= x0) & (q <= x1) ]
    return (zz.max() >= y0) and (zz.min() <= y1)


def test_the_label_avoids_the_curve():
    ti      = _ti( 4.0 * np.exp( -0.5 * ((q - 45) / 10.0)**2 ) )
    fig, ax = plt.subplots()
    ti.plot( ax=ax )
    h       = ti.plot_threshold_label( ax=ax )
    fig.canvas.draw()
    assert not _label_crosses_curve( ax, h, ti )
    plt.close( fig )


def test_pos_overrides_the_automatic_placement():
    ti      = _ti( 4.0 * np.exp( -0.5 * ((q - 45) / 10.0)**2 ) )
    fig, ax = plt.subplots()
    ti.plot( ax=ax )
    h       = ti.plot_threshold_label( ax=ax, pos=(40, 3.0) )
    assert h.get_position() == (40, 3.0)
    plt.close( fig )


def test_the_label_is_left_justified_when_no_clear_position_exists():
    ti      = _ti( 0 * q )
    ti.z[:] = ti.zc + 0.1 * np.sin( q )        # the curve runs along the threshold everywhere
    fig, ax = plt.subplots()
    ti.plot( ax=ax )
    h       = ti.plot_threshold_label( ax=ax )
    assert h.get_position()[0] == q.min()
    plt.close( fig )


def _boxes_cross_curve(ax, hs, ti):
    r = ax.figure.canvas.get_renderer()
    for h in hs:
        bb = h.get_bbox_patch().get_window_extent( r )
        (x0, y0), (x1, y1) = ax.transData.inverted().transform( [[bb.x0, bb.y0], [bb.x1, bb.y1]] )
        zz = ti.z[ (q >= x0) & (q <= x1) ]
        if zz.size and (zz.max() >= y0) and (zz.min() <= y1):
            return True
    return False


def test_p_values_avoid_the_curve():
    ti      = _ti( 4.0 * np.exp( -0.5 * ((q - 45) / 5.0)**2 ) )
    assert 1 <= ti.nclusters <= 2
    fig, ax = plt.subplots()
    ti.plot( ax=ax )
    hs      = ti.plot_p_values( ax=ax )
    fig.canvas.draw()
    assert not _boxes_cross_curve( ax, hs, ti )
    plt.close( fig )


def test_offsets_turn_off_the_automatic_p_value_placement():
    ti      = _ti( 4.0 * np.exp( -0.5 * ((q - 45) / 5.0)**2 ) )
    fig, ax = plt.subplots()
    ti.plot( ax=ax )
    hs      = ti.plot_p_values( ax=ax, offset_all_clusters=(0, 0) )
    assert [h.get_position() for h in hs] == [c.centroid for c in ti.clusters]
    plt.close( fig )
