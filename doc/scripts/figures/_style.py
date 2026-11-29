'''
Light and dark styles shared by the documentation figure scripts.

Every figure script draws each figure twice with ``savepair``, once under the
default (light) style and once under ``DARK``. The two images are written to
doc/source/_static/figures/<section>/<page>/ as <name>_light.png and
<name>_dark.png, and the page shows them with the theme's ``only-light`` and
``only-dark`` classes.

A drawing function must not use literal black, white or gray. It uses
``fg()`` and ``gray()`` instead, which resolve to the colors of the active
style. **spm1d** plotting functions resolve their default colors in the same
way.
'''

# Copyright (C) 2026  Todd Pataky


import os

import matplotlib
matplotlib.use( 'Agg' )
from matplotlib import pyplot as plt


#  matched to the theme's dark surface (#14181e)
DARK = {
    'figure.facecolor' : '#14181e',
    'axes.facecolor'   : '#14181e',
    'savefig.facecolor': '#14181e',
    'text.color'       : '#ced6dd',
    'axes.labelcolor'  : '#ced6dd',
    'axes.edgecolor'   : '#48566b',
    'xtick.color'      : '#ced6dd',
    'ytick.color'      : '#ced6dd',
    'grid.color'       : '#48566b',
    'legend.facecolor' : '#222832',
    'legend.edgecolor' : '#48566b',
}

#  spm1d logo palette, darkest first
PALETTE = ('#08343f', '#0e6e84', '#2eb0ce', '#6fd3e8')

ROOT    = os.path.dirname( os.path.abspath( __file__ ) )
STATIC  = os.path.join( ROOT, '..', '..', 'source', '_static', 'figures' )


def isdark():
    '''Whether the active style is the dark one.'''
    return plt.rcParams['axes.facecolor'] == DARK['axes.facecolor']


def fg():
    '''Foreground color of the active style (black or light gray).'''
    return plt.rcParams['text.color']


def gray(level):
    '''
    A gray at a fixed distance from the background. *level* is the value on
    white, so 0.8 stays 0.8 in the light style and becomes 0.2 in the dark one.
    '''
    return '%.3f' % ((1.0 - level) if isdark() else level)


def outdir(script):
    '''Output folder of a figure script:  the script's path below figures/.'''
    rel = os.path.relpath( os.path.splitext( os.path.abspath( script ) )[0], ROOT )
    return os.path.normpath( os.path.join( STATIC, rel ) )


def savepair(draw, script, name, dpi=150):
    '''
    Call ``draw()`` under each style and save the figure that it returns as
    <name>_light.png and <name>_dark.png in the script's output folder.
    '''
    folder = outdir( script )
    os.makedirs( folder, exist_ok=True )
    for tag, rc in ( ('light', {}), ('dark', DARK) ):
        with plt.rc_context( rc ):
            fig = draw()
            fpath = os.path.join( folder, f'{name}_{tag}.png' )
            fig.savefig( fpath, dpi=dpi )
            plt.close( fig )
        print( 'written', os.path.relpath( fpath, os.path.join( ROOT, '..', '..' ) ) )
