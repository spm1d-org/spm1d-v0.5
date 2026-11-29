'''
Effect panels:  spm1d.plot.plot_effect / plot_effects, their SPM methods, and
the label_colors option of plot_cluster_bars.
'''

import numpy as np
import pytest
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.offsetbox import AnchoredOffsetbox

import spm1d
from spm1d import rng, stats


@pytest.fixture(scope='module')
def FFi():
    q  = np.arange( 101 )
    mu = np.zeros( (2, 3, 101) )
    mu[1] += 1.5 * np.exp( -0.5 * ((q - 30) / 8)**2 )
    y, A, B = rng.anova2( nlevels=(2, 3), nsubj=8, Q=101, fwhm=15, mu=mu, sd=1, seed=0 )
    return stats.anova2( y, A, B ).inference( 0.05 )


@pytest.fixture(scope='module')
def FFi3():
    y, A, B, C = rng.anova3( nlevels=(2, 2, 2), nsubj=6, Q=51, fwhm=15, seed=1 )
    return stats.anova3( y, A, B, C ).inference( 0.05 )


def _nlines(ax):
    return len( [l for l in ax.get_lines() if l.get_label() and not l.get_label().startswith('_')] )


@pytest.mark.parametrize( 'style', ['means', 'differences'] )
def test_plot_effects_lays_out_one_panel_per_effect(FFi, style):
    axs, axbs = FFi.plot_effects( style=style )
    assert len( axs ) == 3 and len( axbs ) == 3
    assert [ax.get_title() for ax in axs] == ['Effect: Main A', 'Effect: Main B', 'Effect: Interaction A:B']
    assert _nlines( axs[0] ) == 2 and _nlines( axs[1] ) == 3           # level means
    assert _nlines( axs[2] ) == (6 if style == 'means' else 3)         # cell means, or A1 - A0 at each B
    assert axbs[0].get_shared_x_axes().joined( axbs[0], axs[0] )        # bars share the panel's x axis
    assert axs[0].title.get_color() == 'C0' and axs[2].title.get_color() == 'C2'
    plt.close( 'all' )


def test_three_way_layout_and_colors(FFi3):
    axs, axbs = FFi3.plot_effects( colors=['k'] * 7 )
    assert len( axs ) == 7
    assert all( ax.title.get_color() == 'k' for ax in axs )
    rows = sorted( { round(ax.get_position().y0, 2) for ax in axs } )
    assert len( rows ) == 2                                             # main effects on one row, interactions on the other
    plt.close( 'all' )


def test_plot_effect_before_inference_draws_no_bars(FFi):
    FF  = stats.anova2( FFi[0].fit.y, FFi[0].design.factors[0].A, FFi[0].design.factors[1].A )
    fig, ax = plt.subplots()
    ax2, axb = FF[2].plot_effect( ax=ax )
    assert ax2 is ax and axb is None
    assert _nlines( ax ) == 6 and not ax.patches
    plt.close( 'all' )


def test_bad_arguments(FFi):
    with pytest.raises( ValueError, match='style' ):
        FFi[0].plot_effect( style='lines' )
    F0 = stats.anova2( FFi[0].fit.y[:, 0], FFi[0].design.factors[0].A, FFi[0].design.factors[1].A )
    with pytest.raises( ValueError, match='0D' ):
        F0.plot_effects()
    t  = stats.regress( FFi[0].fit.y, np.arange( 48.0 ) )
    with pytest.raises( ValueError, match='design factors' ):
        spm1d.plot.plot_effect( t )
    plt.close( 'all' )


def test_label_colors_color_parts_of_the_row_labels():
    y, A = rng.anova1( nlevels=3, nsubj=10, Q=51, fwhm=15, mu=[0, 0, 3], seed=2 )
    Fi   = stats.anova1( y, A, cov_model='iid' ).inference( 0.05 )
    phi  = Fi.posthoc( correction='bonf' )
    fig, ax = plt.subplots()
    spm1d.plot.plot_cluster_bars( [Fi, *phi], ax=ax, labels=['ANOVA', *phi.labels],
                                  label_colors={'A0': 'C0', 'A1': 'C1', 'A2': 'C2'} )
    boxes = [ a for a in ax.artists if isinstance(a, AnchoredOffsetbox) ]
    assert len( boxes ) == 4                                            # one colored label per row
    assert all( t.get_text() == '' for t in ax.get_yticklabels() )     # the plain labels are blanked
    plt.close( 'all' )


def test_datum_is_drawn_without_widening_the_y_limits(FFi):
    fig, ax = plt.subplots()
    FFi[0].plot_effect( ax=ax, bars=False )                                 # level means straddle zero
    zero = [ l for l in ax.get_lines() if l.get_linestyle() == ':' ]
    assert len( zero ) == 1
    y  = FFi[0].fit.y + 50.0                                                # all data far from zero
    FF = stats.anova2( y, FFi[0].design.factors[0].A, FFi[0].design.factors[1].A )
    fig, ax = plt.subplots()
    FF[0].plot_effect( ax=ax )
    assert not [ l for l in ax.get_lines() if l.get_linestyle() == ':' ]
    assert ax.get_ylim()[0] > 40                                            # limits follow the data, not the datum
    plt.close( 'all' )
