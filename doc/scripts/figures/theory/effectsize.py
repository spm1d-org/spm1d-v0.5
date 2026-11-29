'''
Figure of the "Effect sizes" theory page:  the effect size continua of the
paired t test of the plantar arch angle data, drawn by es.plot().
'''

import os, sys
from matplotlib import pyplot as plt
import spm1d
import jikudata as jd
sys.path.insert( 0, os.path.join( os.path.dirname( os.path.abspath( __file__ ) ), '..' ) )
from _style import savepair


dataset = jd.PlantarArchAngle()
y, A    = dataset.y, dataset.x
yA, yB  = y[ A == 0 ], y[ A == 1 ]
es      = spm1d.stats.ttest_paired( yA, yB ).effect_size()


def draw():
    fig, ax = plt.subplots( figsize=(6, 4), tight_layout=True )
    es.plot( ax=ax )
    return fig


savepair( draw, __file__, 'effectsize_1d' )
