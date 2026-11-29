'''
Render the gallery thumbnails for the "New in 0.5" section.  Each thumbnail
is the conceptual figure that the example script itself produces (or a crop
of it);  the scripts point at these images with
"sphinx_gallery_thumbnail_path".

    python make_thumbs.py          # writes source/_static/thumbs/<name>.png

Run after changing a feature example or its dataset;  the images are tracked.
'''

import os, glob, runpy
import numpy as np
import matplotlib
matplotlib.use( 'Agg' )
from matplotlib import pyplot as plt
from matplotlib.transforms import Bbox

HERE    = os.path.dirname( os.path.abspath(__file__) )
SRC     = os.path.join( HERE, 'source', 'gallery_src', 'new_features' )
OUT     = os.path.join( HERE, 'source', '_static', 'thumbs' )
ASPECT  = 400 / 280          # sphinx_gallery_conf['thumbnail_size']
WIDTH   = 800                # pixels (2x the displayed width)
os.makedirs( OUT, exist_ok=True )



def _inches(fig, bbox_display):
    return Bbox( fig.dpi_scale_trans.inverted().transform( bbox_display ) )

def axes_bbox(ax, x=None, y=None, ticklabels=False):
    '''
    Bbox (figure inches) of a region of an axes.  x and y are data-coordinate
    ranges (None:  the axes limits);  ticklabels=True adds the tick labels.
    '''
    fig = ax.figure
    fig.canvas.draw()
    if ticklabels and (x is None) and (y is None):
        return _inches( fig, ax.get_tightbbox( fig.canvas.get_renderer() ) )
    x0, x1 = ax.get_xlim() if x is None else x
    y0, y1 = ax.get_ylim() if y is None else y
    pts    = ax.transData.transform( [[x0, y0], [x1, y1]] )
    return _inches( fig, Bbox( pts ) )

def union(*bboxes):
    return Bbox.union( bboxes )

def with_aspect(bbox, aspect=ASPECT, anchor='center'):
    '''
    Expand a Bbox to the thumbnail aspect ratio.  anchor:  where the original
    region sits in the expanded one when the height grows ('center', 'bottom'
    keeps the bottom edge, 'top' keeps the top edge).
    '''
    w, h = bbox.width, bbox.height
    if w / h < aspect:
        dw = aspect * h - w
        return Bbox.from_extents( bbox.x0 - dw / 2, bbox.y0, bbox.x1 + dw / 2, bbox.y1 )
    dh = w / aspect - h
    if anchor == 'bottom':
        return Bbox.from_extents( bbox.x0, bbox.y0, bbox.x1, bbox.y1 + dh )
    if anchor == 'top':
        return Bbox.from_extents( bbox.x0, bbox.y0 - dh, bbox.x1, bbox.y1 )
    return Bbox.from_extents( bbox.x0, bbox.y0 - dh / 2, bbox.x1, bbox.y1 + dh / 2 )

def save(fig, bbox, name, pad=0.08, anchor='top'):
    bbox = Bbox.from_extents( bbox.x0 - pad, bbox.y0 - pad, bbox.x1 + pad, bbox.y1 + 0.02 )   # little padding above:  keep titles out
    bbox = with_aspect( bbox, anchor=anchor )
    fig.savefig( os.path.join( OUT, name + '.png' ), bbox_inches=bbox, dpi=WIDTH / bbox.width, facecolor='w' )

def run(name):
    '''Run an example script, return its namespace and its figures (in creation order).'''
    plt.close( 'all' )
    np.random.seed( 0 )
    ns   = runpy.run_path( os.path.join( SRC, name + '.py' ) )
    figs = [ plt.figure( n ) for n in plt.get_fignums() ]
    return ns, figs



#  ---- one crop per feature ----------------------------------------------
#
#  Most features draw their conceptual figure first and fill it, so the
#  thumbnail is that figure's tight bounding box.  The exceptions crop a
#  region of a figure.

def whole(name, index=0):
    ns, figs = run( name )
    fig = figs[index]
    fig.canvas.draw()
    save( fig, fig.get_tightbbox( fig.canvas.get_renderer() ), name, pad=0.05 )   # already in inches

def thumb_01_covariance_models():   whole( 'covariance_models' )
def thumb_02_ancova():              whole( 'ancova' )
def thumb_03_manova():              whole( 'manova' )

def thumb_04_formulas():
    #  the formula alone, rendered as in the example's figure
    ns, figs = run( 'formulas' )
    txt  = [ t for t in figs[-1].axes[0].texts if 'group' in t.get_text() ][0]
    fig  = plt.figure( figsize=(8, 8 / ASPECT) )
    fig.text( 0.5, 0.5, txt.get_text(), ha='center', va='center', fontsize=34, family='monospace',
              bbox=dict( boxstyle='round,pad=0.5', facecolor='#e6f4f8', edgecolor='#0e6e84' ) )
    fig.savefig( os.path.join( OUT, 'formulas.png' ), dpi=WIDTH / 8, facecolor='w' )

def thumb_05_cluster_plots():       whole( 'cluster_plots' )
def thumb_06_posthoc():             whole( 'posthoc' )
def thumb_07_effect_size():         whole( 'effect_size' )
def thumb_08_p_zmax():              whole( 'p_zmax' )
def thumb_09_normality():           whole( 'normality' )
def thumb_10_sphericity():          whole( 'sphericity' )
def thumb_11_directional():         whole( 'directional' )
def thumb_12_inference_methods():   whole( 'inference_methods' )
def thumb_13_roi():                 whole( 'roi' )
def thumb_14_mv_smoothness():       whole( 'mv_smoothness' )
def thumb_15_rng():                 whole( 'rng' )
def thumb_16_saving():              whole( 'saving' )



if __name__ == '__main__':
    for name, f in sorted( globals().items() ):
        if name.startswith( 'thumb_' ):
            f()
            print( name )
