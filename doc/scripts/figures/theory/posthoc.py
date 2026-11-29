'''
Figure of the "Post hoc tests" theory page.

The figure shows the three-speed walking dataset of the post hoc gallery
example with the main test clusters as bands on the group means and the post
hoc clusters as color-split bars beneath them. The "A0 - A1" comparison has a
significant cluster at about 75% time where the main test is not significant.
'''

import os, sys
from matplotlib import pyplot as plt
import spm1d
import jikudata as jd
sys.path.insert( 0, os.path.join( os.path.dirname( os.path.abspath( __file__ ) ), '..' ) )
from _style import savepair, fg


dataset   = jd.SpeedGRFcategoricalRM()
y, (A, S) = dataset.y, dataset.x.T
Fi        = spm1d.stats.anova1rm( y, A, S ).inference( 0.05 )
phi       = Fi.posthoc( correction='bonf' )


def draw():
    colors = {'A0': '#2eb0ce', 'A1': fg(), 'A2': '#0e6e84'}
    fig, (ax0, ax1) = plt.subplots( 2, 1, figsize=(8, 6), sharex=True, gridspec_kw=dict(height_ratios=[3, 1]), tight_layout=True )
    for a, label in zip( (0, 1, 2), ('slow', 'normal', 'fast') ):
        spm1d.plot.plot_mean_sd( y[A == a], ax=ax0, linecolor=colors[f'A{a}'], facecolor=colors[f'A{a}'], label=label )
    Fi.plot_cluster_patches( ax=ax0 )
    ax0.legend( frameon=False )
    ax0.set_ylabel( 'Vertical ground reaction force' )
    ax0.text( 0.01, 0.98, 'Main test', transform=ax0.transAxes, ha='left', va='top' )
    phi.plot_cluster_bars_colorsplit( ax=ax1, colors=colors, pvalues=True, height=0.6 )
    ax1.text( 0.01, 0.98, 'Post hoc', transform=ax1.transAxes, ha='left', va='top' )
    ax1.set_xlabel( 'Time (%)' )
    return fig


savepair( draw, __file__, 'posthoc_colorsplit', dpi=120 )
