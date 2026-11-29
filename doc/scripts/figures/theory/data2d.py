'''
Figures of the "2D data" theory page:  the mean pressure image of each task,
and the t-value image with its thresholded version.
'''

import os, sys
import numpy as np
from matplotlib import pyplot as plt
import spm1d
sys.path.insert( 0, os.path.join( os.path.dirname( os.path.abspath( __file__ ) ), '..' ) )
plt.rc( 'font', size=12 )
from _style import savepair


DATA  = os.path.join( os.path.dirname( __file__ ), '..', '..', '..', 'source', 'gallery_src', 'nonparametric', 'data', 'pressure2d.npy' )
Y     = np.load( DATA )
y     = Y.reshape( 20, -1 )
eps   = np.finfo( float ).eps
i     = (y[:10].std( axis=0 ) > eps) & (y[10:].std( axis=0 ) > eps)
np.random.seed( 0 )
ti    = spm1d.stats.ttest2( y[:10, i], y[10:, i] ).inference( 0.05, method='perm', nperm=10000 )
z     = np.zeros( y.shape[1] )
z[i]  = ti.z
Z     = z.reshape( Y.shape[1:] )
Zi    = np.where( np.abs( Z ) > ti.zc, Z, 0 )
r, c  = np.nonzero( Y.sum( axis=0 ) )


def _pair(images, labels, cbarlabel, **kwargs):
    fig, axs = plt.subplots( 1, 2, figsize=(6, 4.5), layout='constrained' )
    for ax, im, label in zip( axs, images, labels ):
        h = ax.imshow( np.ma.masked_array( im, im == 0 ), origin='lower', **kwargs )
        ax.set_xlim( c.min() - 1, c.max() + 1 )
        ax.set_ylim( r.min() - 1, r.max() + 1 )
        ax.set_xticks( [] )
        ax.set_yticks( [] )
        for s in ax.spines.values():
            s.set_visible( False )
        ax.set_xlabel( label )
    fig.colorbar( h, ax=axs, label=cbarlabel )
    return fig


def means():
    m = (Y[:10].mean( axis=0 ), Y[10:].mean( axis=0 ))
    return _pair( m, ('Backward leaning', 'Forward leaning'), 'Mean pressure (kPa)', cmap='viridis', vmin=0, vmax=max( mm.max() for mm in m ) )


def results():
    return _pair( (Z, Zi), ('t value', 'Thresholded at zc'), 't value', cmap='RdBu_r', vmin=-15, vmax=15 )


savepair( means, __file__, 'data2d_means' )
savepair( results, __file__, 'data2d_results' )
