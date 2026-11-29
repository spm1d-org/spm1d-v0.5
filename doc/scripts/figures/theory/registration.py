'''
Figures of the "Registration" theory page:  the original and linearly
registered kinematic trajectories, the linear and nonlinear registration
results, the SRSF displacement fields and the regressions of the Lencioni et
al. (2019) knee flexion data. Requires registration1d and jiku-data.
'''

import os, sys
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import registration1d as reg1d
import spm1d
import jikudata as jd
sys.path.insert( 0, os.path.join( os.path.dirname( os.path.abspath( __file__ ) ), '..' ) )
plt.rc( 'font', size=12 )
from _style import savepair, fg, PALETTE


DATA  = os.path.join( os.path.dirname( __file__ ), '..', '..', '..', 'source', 'theory', 'data', 'kinematics_unequal.npy' )
y0    = list( np.load( DATA, allow_pickle=True ) )
y     = reg1d.register_linear( y0, n=101 ).y
rlm   = reg1d.register_landmark( y, kinds=('zero',) )
rsr   = reg1d.register_srsf( y, max_iter=5 )
LW    = 0.8


def linear():
    fig, axs = plt.subplots( 1, 2, figsize=(8, 3.2), sharey=True, tight_layout=True )
    for yy in y0:
        axs[0].plot( yy, color=fg(), lw=LW )
    axs[1].plot( y.T, color=fg(), lw=LW )
    axs[0].set_title( 'Original' )
    axs[1].set_title( 'Linearly registered (101 points)' )
    axs[0].set_xlabel( 'Frame' )
    axs[1].set_xlabel( 'Time (%)' )
    return fig


def nonlinear():
    fig, axs = plt.subplots( 1, 3, figsize=(11, 3.2), sharey=True, tight_layout=True )
    for ax, yy, title in zip( axs, (y, rlm.y, rsr.y), ('Linear', 'Landmark (zero crossing)', 'Elastic (SRSF)') ):
        ax.plot( yy.T, color=fg(), lw=LW )
        ax.set_title( title )
        ax.set_xlabel( 'Time (%)' )
    return fig


def displacement():
    fig, ax = plt.subplots( figsize=(6, 3.5), tight_layout=True )
    ax.plot( rsr.warps.displacement_field().T, color=fg(), lw=LW )
    ax.axhline( 0, color=fg(), ls=':', lw=1.5 )
    ax.set_title( 'SRSF displacement fields' )
    ax.set_xlabel( 'Time (%)' )
    ax.set_ylabel( 'Displacement' )
    return fig


def lencioni():
    names    = ('Lencioni2019', 'Lencioni2019Registered', 'Lencioni2019Warps')
    titles   = ('Linearly registered', 'Nonlinearly registered', 'Displacement fields')
    ylabels  = ('Knee flexion (deg)', 'Knee flexion (deg)', 'Displacement (%)')
    cmap     = LinearSegmentedColormap.from_list( 'spm1d', PALETTE )
    fig, axs = plt.subplots( 2, 3, figsize=(11, 6), layout='constrained' )
    for ax0, ax1, name, title, ylabel in zip( axs[0], axs[1], names, titles, ylabels ):
        d    = getattr( jd, name )()
        ti   = spm1d.stats.regress( d.y, d.x ).inference( 0.05 )
        norm = plt.Normalize( d.x.min(), d.x.max() )
        q    = np.arange( 101 )  if (d.y.shape[1] == 101)  else np.arange( 1, 100 )   # the warps omit both end points
        for yy, xx in zip( d.y, d.x ):
            ax0.plot( q, yy, color=cmap( norm( xx ) ), lw=0.8 )
        ax0.set_title( title )
        ax0.set_ylabel( ylabel )
        ti.plot( ax=ax1 )
        ax1.set_xlabel( 'Time (%)' )
    cb = fig.colorbar( plt.cm.ScalarMappable( norm=norm, cmap=cmap ), ax=axs[0] )
    cb.set_label( 'Age (years)' )
    return fig


savepair( linear, __file__, 'registration_linear' )
savepair( nonlinear, __file__, 'registration_nonlinear' )
savepair( displacement, __file__, 'registration_displacement' )
savepair( lencioni, __file__, 'registration_lencioni' )
