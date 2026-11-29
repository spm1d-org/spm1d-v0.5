'''
spm1d.plot.plot_roi:  one shaded rectangle per contiguous region.
'''

import numpy as np
import pytest
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.colors import to_rgba

import spm1d


Q = 101


@pytest.fixture
def ax():
    fig, ax = plt.subplots()
    ax.set_ylim( -2, 3 )
    yield ax
    plt.close( fig )


def _rectangles(ax):
    pc = [c for c in ax.collections if isinstance(c, PatchCollection)]
    assert len(pc) == 1
    return pc[0], [p.vertices for p in pc[0].get_paths()]


def _roi(*segments):
    roi = np.zeros( Q, dtype=bool )
    for q0, q1 in segments:
        roi[q0:q1] = True
    return roi


def test_one_rectangle_per_region(ax):
    spm1d.plot.plot_roi( _roi((20, 60), (80, 90)), ax=ax )
    pc, verts = _rectangles( ax )
    assert len(verts) == 2
    x = [(v[:, 0].min(), v[:, 0].max()) for v in verts]
    assert x == [(20, 59), (80, 89)]


def test_rectangles_span_current_ylim(ax):
    spm1d.plot.plot_roi( _roi((20, 60)), ax=ax )
    pc, verts = _rectangles( ax )
    assert (verts[0][:, 1].min(), verts[0][:, 1].max()) == (-2, 3)


def test_ylim_argument(ax):
    spm1d.plot.plot_roi( _roi((20, 60)), ax=ax, ylim=(0, 1) )
    pc, verts = _rectangles( ax )
    assert (verts[0][:, 1].min(), verts[0][:, 1].max()) == (0, 1)


def test_colors_and_alpha(ax):
    spm1d.plot.plot_roi( _roi((20, 60)), ax=ax, facecolor='r', edgecolor='b', alpha=0.25 )
    pc, verts = _rectangles( ax )
    assert np.allclose( pc.get_facecolor()[0], to_rgba('r', 0.25) )
    assert np.allclose( pc.get_edgecolor()[0], to_rgba('b', 0.25) )


def test_empty_roi_draws_nothing(ax):
    spm1d.plot.plot_roi( _roi(), ax=ax )
    pc, verts = _rectangles( ax )
    assert len(verts) == 0


def test_default_axes_are_current_axes(ax):
    plt.sca( ax )
    assert spm1d.plot.plot_roi( _roi((20, 60)) ) is None
    pc, verts = _rectangles( ax )
    assert len(verts) == 1
