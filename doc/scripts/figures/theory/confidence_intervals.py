'''
Figure of the "Confidence intervals" theory page.

The left panel shows the paired-sample confidence interval for the plantar
arch angle data as the mean difference with the random field theory interval
as a band. The dashed lines show the narrower pointwise interval. The right
panel shows the paired t statistic with its critical threshold. The interval
excludes zero where the t statistic exceeds the threshold.
'''

import os, sys
from matplotlib import pyplot as plt
from scipy import stats
import spm1d
import jikudata as jd
sys.path.insert( 0, os.path.join( os.path.dirname( os.path.abspath( __file__ ) ), '..' ) )
from _style import savepair, fg


dataset   = jd.PlantarArchAngle()
y, A      = dataset.y, dataset.x
yA, yB    = y[ A == 0 ], y[ A == 1 ]
ci        = spm1d.stats.ci_pairedsample( yA, yB, 0.05 )
ti        = spm1d.stats.ttest_paired( yA, yB ).inference( 0.05, dirn=0 )
#  pointwise interval:  the same standard error with the 0D critical t value
hc0       = ci.hc * stats.t.isf( 0.025, ti.df[1] ) / ci.zc


def draw():
    fig, (ax0, ax1) = plt.subplots( 1, 2, figsize=(10, 4), tight_layout=True )
    ci.plot( ax=ax0, linecolor=fg(), facecolor='#2eb0ce', edgecolor='#2eb0ce', alpha=0.4 )
    ax0.plot( ci.mean - hc0, color=fg(), ls='--', lw=0.8 )
    ax0.plot( ci.mean + hc0, color=fg(), ls='--', lw=0.8, label='Pointwise interval' )
    ax0.axhline( 0, color=fg(), lw=0.5 )
    ax0.fill_between( [], [], color='#2eb0ce', alpha=0.4, label='RFT interval' )
    ax0.legend( frameon=False, loc='upper left' )
    ax0.set_xlabel( 'Time (%)' )
    ax0.set_ylabel( 'Mean difference' )
    ax0.set_title( 'Confidence interval' )
    ti.plot( ax=ax1 )
    ti.plot_threshold_label( ax=ax1 )
    ax1.set_xlabel( 'Time (%)' )
    ax1.set_title( 'Paired t test' )
    return fig


savepair( draw, __file__, 'ci_1d', dpi=120 )
