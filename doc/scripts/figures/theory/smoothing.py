'''
Figures of the "Smoothing" theory page:  random continua before and after
smoothing, and a step function smoothed with circular and nearest-value
boundaries.
'''

import os, sys
import numpy as np
from matplotlib import pyplot as plt
from scipy.ndimage import gaussian_filter1d
import spm1d
sys.path.insert( 0, os.path.join( os.path.dirname( os.path.abspath( __file__ ) ), '..' ) )
plt.rc( 'font', size=12 )
from _style import savepair, fg


def example():
    np.random.seed( 0 )
    y0 = np.random.randn( 5, 101 )
    y  = spm1d.util.smooth( y0, fwhm=10 )
    fig, axs = plt.subplots( 1, 2, figsize=(8, 3.2), sharey=True, tight_layout=True )
    axs[0].plot( y0.T, color=fg(), lw=0.8 )
    axs[1].plot( y.T, color=fg(), lw=0.8 )
    axs[0].set_title( 'Before smoothing' )
    axs[1].set_title( 'After smoothing (FWHM = 10)' )
    return fig


def boundary():
    y0 = np.zeros( 101 )
    y0[50:] = 1
    sd = 10 / np.sqrt( 8 * np.log( 2 ) )
    fig, ax = plt.subplots( figsize=(6, 3.2), tight_layout=True )
    ax.plot( y0, color=fg(), ls=':', lw=1.5, label='Original' )
    ax.plot( spm1d.util.smooth( y0, fwhm=10 ), color=fg(), lw=1.5, label='spm1d.util.smooth' )
    ax.plot( gaussian_filter1d( y0, sd, mode='nearest' ), color='C0', ls='--', lw=1.5, label="mode='nearest'" )
    ax.legend( fontsize=9 )
    ax.set_xlabel( 'Domain position' )
    return fig


savepair( example, __file__, 'smoothing_example' )
savepair( boundary, __file__, 'smoothing_boundary' )
