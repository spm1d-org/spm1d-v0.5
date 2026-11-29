'''
A sphinx-gallery image scraper that writes each gallery figure as a light and
dark pair.

sphinx-gallery runs each example once, so the dark image cannot be drawn
under a dark style the way the figure scripts in doc/scripts/figures/ do it.
The figure is instead copied after it has been drawn and the copy is
recolored:  every gray (black, white and the grays between them) is mapped
onto the theme's dark range, so a black line becomes the dark-theme text color
and a white background becomes the dark surface. Colored elements keep their
hue, and a color too dark for the dark surface is lightened. Spines take the
dark-theme edge color.

The light images are written by sphinx-gallery's own matplotlib scraper. Each
dark image is written beside its light image with "_dark" after the figure
number (sphx_glr_ttest_001_dark.png), so that the names stay unique when
Sphinx gathers all images into one folder. A figure that cannot be copied is
shown in its light version only.

Used from conf.py as  'image_scrapers': ('scraper_lightdark.scraper',).

The thumbnails are paired by "dark_thumbnails", which conf.py runs after
sphinx-gallery has written the gallery. A thumbnail drawn from an example
figure is scaled from that figure's dark image. A thumbnail given by
"sphinx_gallery_thumbnail_path" is an image rather than a figure, so its dark
version is derived from the image itself:  lightness is mapped onto the dark
range while hue and saturation are kept. Each gallery index page then shows
the light or dark thumbnail with the theme.
'''

# Copyright (C) 2026  Todd Pataky


import colorsys
import os
import pickle
import re


BG    = (0x14/255, 0x18/255, 0x1e/255)      # theme dark surface
INK   = (0xce/255, 0xd6/255, 0xdd/255)      # theme dark text
EDGE  = '#48566b'                           # theme dark edges


def _isgray(rgba):
    #  near-grays such as a pale tinted text box count as gray, so that they
    #  stay behind the text drawn on them
    r, g, b = rgba[:3]
    return max( r, g, b ) - min( r, g, b ) < 0.08


def _map(rgba):
    '''
    Map a gray onto the dark range, keeping alpha. A color keeps its hue and
    is only lightened when it is too dark to be seen on the dark surface.
    '''
    if not _isgray( rgba ):
        r, g, b = rgba[:3]
        if 0.299 * r + 0.587 * g + 0.114 * b >= 0.25:
            return tuple( rgba )
        h, l, sat = colorsys.rgb_to_hls( r, g, b )
        return colorsys.hls_to_rgb( h, 0.82, sat ) + (rgba[3],)
    v = 1 - sum( rgba[:3] ) / 3
    return tuple( b + v * (i - b) for b, i in zip( BG, INK ) ) + (rgba[3],)


def _maparray(colors):
    return [_map( c ) for c in colors]


def recolor(fig):
    '''Recolor a drawn figure in place for the dark theme.'''
    from matplotlib import colors as mcolors
    from matplotlib.collections import Collection
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.spines import Spine
    from matplotlib.text import Text
    rgba = mcolors.to_rgba
    for a in fig.findobj():
        if isinstance( a, Spine ):
            if _isgray( rgba( a.get_edgecolor() ) ):
                a.set_edgecolor( EDGE )
        elif isinstance( a, Patch ):
            a.set_facecolor( _map( a.get_facecolor() ) )
            a.set_edgecolor( _map( a.get_edgecolor() ) )
        elif isinstance( a, Line2D ):
            a.set_color( _map( rgba( a.get_color() ) ) )
            for get, set_ in ((a.get_markerfacecolor, a.set_markerfacecolor), (a.get_markeredgecolor, a.set_markeredgecolor)):
                c = get()
                if not (isinstance( c, str ) and c in ('none', 'None', 'auto')):
                    set_( _map( rgba( c ) ) )
        elif isinstance( a, Collection ):
            a.set_facecolor( _maparray( a.get_facecolor() ) )
            a.set_edgecolor( _maparray( a.get_edgecolor() ) )
        elif isinstance( a, Text ):
            a.set_color( _map( rgba( a.get_color() ) ) )


def _paths(rst):
    '''Image paths in the order of their figures:  [(path, {mult: path}), ...].'''
    out = []
    for m in re.finditer( r'\.\. image-sg:: (\S+)\n((?:\s+:[^\n]*\n)*)', rst ):
        srcset = re.search( r':srcset: ([^\n]*)', m.group(2) )
        hi     = {}
        if srcset:
            for item in srcset.group(1).split( ',' ):
                parts = item.split()
                if len( parts ) == 2:
                    hi[ float( parts[1].rstrip( 'x' ) ) ] = parts[0]
        out.append( (m.group(1), hi) )
    return out


def _dark(path):
    #  sphx_glr_ttest_001.png and its high-resolution sphx_glr_ttest_001_2_00x.png
    return re.sub( r'(_\d{3})((?:_\d+_\d+x)?\.\w+)$', r'\1_dark\2', path )


def _classed(rst, tag):
    #  "image-sg" writes the first of its classes only, so the theme's
    #  only-light and only-dark classes go on a container around the images
    body = '\n'.join( ('    ' + line) if line.strip() else '' for line in rst.strip( '\n' ).split( '\n' ) )
    return f'\n\n.. container:: only-{tag}\n\n{body}\n'


def scraper(block, block_vars, gallery_conf, **kwargs):
    import matplotlib
    import matplotlib.pyplot as plt
    from sphinx_gallery.scrapers import matplotlib_scraper
    try:
        copies = [pickle.dumps( plt.figure( n ) ) for n in plt.get_fignums()]
    except Exception:
        copies = None
    rst = matplotlib_scraper( block, block_vars, gallery_conf, **kwargs )     # writes the light images and closes the figures
    if not rst.strip() or not copies:
        return rst
    paths = _paths( rst )
    if len( paths ) != len( copies ):
        return rst
    src = gallery_conf['src_dir']
    try:
        for data, (path, hi) in zip( copies, paths ):
            fig  = pickle.loads( data )
            recolor( fig )
            dpi0 = matplotlib.rcParams['savefig.dpi']
            dpi0 = fig.dpi if dpi0 == 'figure' else dpi0
            for mult, p in [(1, path)] + sorted( hi.items() ):
                fpath = os.path.join( src, _dark( p ).lstrip( '/' ) )
                os.makedirs( os.path.dirname( fpath ), exist_ok=True )
                fig.savefig( fpath, dpi=mult * dpi0, facecolor=fig.get_facecolor() )
    except Exception:
        return rst
    finally:
        plt.close( 'all' )
    dark = rst
    for path, hi in paths:
        for p in {path, *hi.values()}:
            dark = dark.replace( p, _dark( p ) )
    return _classed( rst, 'light' ) + _classed( dark, 'dark' )


def _darken(im):
    '''Dark counterpart of a light RGB image (hue and saturation kept).'''
    import numpy as np
    from PIL import Image
    a       = np.asarray( im.convert( 'RGB' ), dtype=float ) / 255
    mx, mn  = a.max( axis=-1 ), a.min( axis=-1 )
    l       = (mx + mn) / 2
    d       = mx - mn
    s       = np.where( d == 0, 0, d / np.where( l < 0.5, mx + mn, 2 - mx - mn ).clip( 1e-12 ) )
    dd      = np.where( d == 0, 1, d )
    r, g, b = a[...,0], a[...,1], a[...,2]
    h       = np.where( mx == r, (g - b) / dd % 6, np.where( mx == g, (b - r) / dd + 2, (r - g) / dd + 4 ) )
    h       = np.where( d == 0, 0, h )
    lb, li  = colorsys.rgb_to_hls( *BG )[1], colorsys.rgb_to_hls( *INK )[1]
    l       = lb + (1 - l) * (li - lb)
    c       = (1 - np.abs( 2 * l - 1 )) * s
    x       = c * (1 - np.abs( h % 2 - 1 ))
    z       = np.zeros_like( h )
    i       = np.floor( h ).astype( int ) % 6
    rgb     = np.stack( [np.choose( i, [c, x, z, z, x, c] ), np.choose( i, [x, c, c, x, z, z] ), np.choose( i, [z, z, x, c, c, x] )], axis=-1 ) + (l - c / 2)[..., None]
    return Image.fromarray( (255 * rgb.clip( 0, 1 )).round().astype( np.uint8 ) )


def dark_thumbnails(app):
    '''Write a dark thumbnail for each example and pair it on the index pages.'''
    import glob
    from PIL import Image
    from sphinx_gallery.utils import scale_image
    conf    = app.config.sphinx_gallery_conf
    src     = app.srcdir
    size    = conf.get( 'thumbnail_size', (400, 280) )
    gallery = os.path.join( src, conf['gallery_dirs'] )
    for script in glob.glob( os.path.join( src, conf['examples_dirs'], '*', '*.py' ) ):
        section = os.path.basename( os.path.dirname( script ) )
        name    = os.path.splitext( os.path.basename( script ) )[0]
        with open( script ) as f:
            text = f.read()
        number  = re.search( r'^#\s*sphinx_gallery_thumbnail_number\s*=\s*(\d+)', text, re.M )
        path    = re.search( r"^#\s*sphinx_gallery_thumbnail_path\s*=\s*['\"](.+?)['\"]", text, re.M )
        images  = os.path.join( gallery, section, 'images' )
        dst     = os.path.join( images, 'thumb', f'sphx_glr_{name}_thumb_dark.png' )
        if path and not number:
            source = os.path.join( src, path.group(1) )
        else:
            source = os.path.join( images, f'sphx_glr_{name}_{int( number.group(1) ) if number else 1:03d}_dark.png' )
        if not os.path.exists( source ) or (os.path.exists( dst ) and os.path.getmtime( dst ) >= os.path.getmtime( source )):
            continue
        os.makedirs( os.path.dirname( dst ), exist_ok=True )
        if path and not number:
            tmp = dst[:-4] + '.full.png'
            _darken( Image.open( source ) ).save( tmp )
            scale_image( tmp, dst, *size )
            os.remove( tmp )
        else:
            scale_image( source, dst, *size )
    #  index pages:  the light thumbnail and, where there is one, the dark one
    pat = re.compile( r'^(\s*)\.\. image:: (/\S+/images/thumb/sphx_glr_\S+)_thumb\.png\n\1  :alt:.*\n', re.M )
    for rst in glob.glob( os.path.join( gallery, '**', 'index.rst' ), recursive=True ):
        with open( rst ) as f:
            s = f.read()
        def pair(m):
            ind, stem = m.group(1), m.group(2)
            if not os.path.exists( os.path.join( src, stem.lstrip( '/' ) + '_thumb_dark.png' ) ):
                return m.group(0)
            return (f'{ind}.. image:: {stem}_thumb.png\n{ind}  :alt:\n{ind}  :class: only-light\n\n'
                    f'{ind}.. image:: {stem}_thumb_dark.png\n{ind}  :alt:\n{ind}  :class: only-dark\n')
        new = pat.sub( pair, s )
        if new != s:
            with open( rst, 'w' ) as f:
                f.write( new )
