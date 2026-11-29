'''
Figure of the "First analyses" page:  the plantar arch angle data and the
paired t test result. The page shows the code that draws it.
'''

import os, sys
from matplotlib import pyplot as plt
import spm1d
import jikudata as jd
sys.path.insert( 0, os.path.join( os.path.dirname( os.path.abspath( __file__ ) ), '..' ) )
from _style import savepair, fg, gray


dataset = jd.PlantarArchAngle()
y, A    = dataset.y, dataset.x
y0      = y[ A == 0 ]
y1      = y[ A == 1 ]
ti      = spm1d.stats.ttest_paired( y1, y0 ).inference( 0.05, dirn=0 )


def draw():
    fig, axs = plt.subplots( 1, 2, figsize=(8, 3.2), tight_layout=True )
    spm1d.plot.plot_mean_sd( y0, ax=axs[0], linecolor=fg(), facecolor=gray( 0.7 ) )
    spm1d.plot.plot_mean_sd( y1, ax=axs[0], linecolor='#0e6e84', facecolor='#2eb0ce' )
    axs[0].set_title( 'Data' )
    ti.plot( ax=axs[1] )
    ti.plot_threshold_label( ax=axs[1] )
    ti.plot_p_values( ax=axs[1] )
    axs[1].set_title( 'Result' )
    return fig


savepair( draw, __file__, 'first_analysis' )
