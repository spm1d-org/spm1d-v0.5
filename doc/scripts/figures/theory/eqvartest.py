'''
Figure of the "Two-sample variance test" theory page:  the ground reaction
forces at speeds 2 and 3 of the SpeedGRF dataset (left) and the variance
ratio with its critical threshold (right).
'''

import os, sys
from matplotlib import pyplot as plt
import spm1d
import jikudata as jd
sys.path.insert( 0, os.path.join( os.path.dirname( os.path.abspath( __file__ ) ), '..' ) )
from _style import savepair, fg, gray


dataset = jd.SpeedGRFcategorical()
y, A    = dataset.y, dataset.x
y2, y3  = y[ A == 2 ], y[ A == 3 ]
Fi      = spm1d.stats.eqvartest( y2, y3 ).inference( 0.05 )


def draw():
    fig, (ax0, ax1) = plt.subplots( 1, 2, figsize=(10, 4), tight_layout=True )
    ax0.plot( y2.T, color=fg(), lw=0.8 )
    ax0.plot( y3.T, color='#2eb0ce', lw=0.8 )
    ax0.plot( [], [], color=fg(), label='Speed 2' )
    ax0.plot( [], [], color='#2eb0ce', label='Speed 3' )
    ax0.legend( frameon=False )
    ax0.set_title( 'SpeedGRF (categorical)' )
    #  eqvartest results have no plot method:  the F continuum is drawn directly
    red = '#ff7b72' if fg() != 'black' else '#d0453a'
    ax1.plot( Fi.z, color=fg(), lw=2 )
    ax1.fill_between( range( Fi.z.size ), Fi.zc, Fi.z, where=Fi.z > Fi.zc, interpolate=True, color=gray( 0.8 ) )
    ax1.axhline( Fi.zc, color=fg(), ls='--', lw=1 )
    ax1.axhline( 1, color=fg(), ls=':', lw=1 )
    ax1.text( 40, Fi.zc + 0.4, rf'$\alpha$={Fi.alpha}:  $F_c$={Fi.zc:.3f}', color=red )
    ax1.set_ylabel( 'F' )
    ax1.set_title( 'spm1d.stats.eqvartest' )
    return fig


savepair( draw, __file__, 'eqvartest' )
