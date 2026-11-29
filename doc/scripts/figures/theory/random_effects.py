'''
Figures of the "Random effects analysis" theory page:  the within-subject
mean ground reaction forces, the level 1 regression slopes and the level 2
one-sample t test of the slopes.
'''

import os, sys
import numpy as np
from matplotlib import pyplot as plt
import spm1d
sys.path.insert( 0, os.path.join( os.path.dirname( os.path.abspath( __file__ ) ), '..' ) )
plt.rc( 'font', size=12 )
from _style import savepair, fg, gray


DATA  = os.path.join( os.path.dirname( __file__ ), '..', '..', '..', 'source', 'gallery_src', 'regression', 'data', 'speed_grf_rfx.npz' )
data  = np.load( DATA )
y, x  = data['y'], data['x']
beta  = np.array( [spm1d.stats.regress( yy, xx ).fit.b[0]   for yy, xx in zip( y, x )] )
XLAB  = 'Time (% stance)'


def means():
    fig, ax = plt.subplots( figsize=(6, 4), tight_layout=True )
    ax.plot( y.mean( axis=1 ).T, color=gray( 0.5 ), lw=1 )
    ax.set_title( 'Within-subject mean GRF' )
    ax.set_xlabel( XLAB )
    ax.set_ylabel( 'GRF (BW)' )
    return fig


def level1():
    fig, ax = plt.subplots( figsize=(6, 4), tight_layout=True )
    ax.plot( beta.T, color=gray( 0.5 ), lw=1 )
    ax.plot( beta.mean( axis=0 ), color=fg(), lw=2.5 )
    ax.axhline( 0, color=fg(), ls=':', lw=1.5 )
    ax.set_title( 'Level 1: regression slopes' )
    ax.set_xlabel( XLAB )
    ax.set_ylabel( 'Slope  (BW / m s$^{-1}$)' )
    return fig


def level2():
    ti = spm1d.stats.ttest( beta ).inference( 0.05 )
    fig, ax = plt.subplots( figsize=(6, 4), tight_layout=True )
    ti.plot( ax=ax )
    ti.plot_threshold_label( ax=ax )
    ax.set_title( 'Level 2: one-sample t test of the slopes' )
    ax.set_xlabel( XLAB )
    return fig


savepair( means, __file__, 'rfx_means' )
savepair( level1, __file__, 'rfx_level1' )
savepair( level2, __file__, 'rfx_level2' )
