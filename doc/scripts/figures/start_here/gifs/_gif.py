'''
Writes each animated GIF as a light and dark pair.

The scripts draw light frames only. The dark frames are derived from them by
mapping lightness onto the theme's dark range while keeping hue and
saturation, so white becomes the dark surface (#14181e), black becomes the
dark-theme text color (#ced6dd) and colored elements keep their color. The
pair is written to doc/source/_static/figures/start_here/gifs/ as
<name>_light.gif and <name>_dark.gif, each only if it differs from the
existing file.
'''

import colorsys, io, os
import numpy as np
from PIL import Image


OUTDIR  = os.path.normpath( os.path.join( os.path.dirname( os.path.abspath( __file__ ) ), '..', '..', '..', '..', 'source', '_static', 'figures', 'start_here', 'gifs' ) )
L_BG    = colorsys.rgb_to_hls( 0x14/255, 0x18/255, 0x1e/255 )[1]
L_INK   = colorsys.rgb_to_hls( 0xce/255, 0xd6/255, 0xdd/255 )[1]


def _rgb_to_hls(a):
    r, g, b = a[...,0], a[...,1], a[...,2]
    mx, mn  = a.max( axis=-1 ), a.min( axis=-1 )
    l       = (mx + mn) / 2
    d       = mx - mn
    s       = np.where( d == 0, 0, d / np.where( l < 0.5, mx + mn, 2 - mx - mn ).clip( 1e-12 ) )
    dd      = np.where( d == 0, 1, d )
    h       = np.where( mx == r, (g - b) / dd % 6, np.where( mx == g, (b - r) / dd + 2, (r - g) / dd + 4 ) ) / 6
    h       = np.where( d == 0, 0, h )
    return h, l, s


def _hls_to_rgb(h, l, s):
    c  = (1 - np.abs( 2 * l - 1 )) * s
    hp = h * 6
    x  = c * (1 - np.abs( hp % 2 - 1 ))
    z  = np.zeros_like( h )
    i  = np.floor( hp ).astype( int ) % 6
    r  = np.choose( i, [c, x, z, z, x, c] )
    g  = np.choose( i, [x, c, c, x, z, z] )
    b  = np.choose( i, [z, z, x, c, c, x] )
    m  = l - c / 2
    return np.stack( [r + m, g + m, b + m], axis=-1 )


def darken(im):
    '''Dark counterpart of a light RGB image.'''
    a       = np.asarray( im, dtype=float ) / 255
    h, l, s = _rgb_to_hls( a )
    l       = L_BG + (1 - l) * (L_INK - L_BG)
    return Image.fromarray( (255 * _hls_to_rgb( h, l, s ).clip( 0, 1 )).round().astype( np.uint8 ) )


def _write(frames, keyframes, fpath):
    sz  = frames[0][0].size
    pal = Image.new( 'RGB', (sz[0], sz[1] * len( keyframes )) )
    for j, im in enumerate( keyframes ):
        pal.paste( im, (0, j * sz[1]) )
    pal = pal.quantize( colors=128, method=Image.Quantize.MEDIANCUT )
    q   = [im.quantize( palette=pal, dither=Image.Dither.NONE ) for im, _ in frames]
    buf = io.BytesIO()
    q[0].save( buf, format='GIF', save_all=True, append_images=q[1:], duration=[ms for _, ms in frames], loop=0, optimize=True, disposal=1 )
    new = buf.getvalue()
    old = open( fpath, 'rb' ).read() if os.path.exists( fpath ) else None
    if new == old:
        status = 'unchanged, not written'
    else:
        with open( fpath, 'wb' ) as f:
            f.write( new )
        status = 'written'
    print( f'{fpath.replace( os.path.expanduser( "~" ), "~", 1 )}: {sz[0]} x {sz[1]} px, {len( frames )} frames, {sum( ms for _, ms in frames ) / 1000:.1f} s ({status})' )


def write_pair(frames, keyframes, name, size):
    '''
    Resize the (image, milliseconds) frames to *size* and write the pair.
    The palette of each GIF is taken from the *keyframes* images.
    '''
    os.makedirs( OUTDIR, exist_ok=True )
    frames    = [(im.resize( size, Image.LANCZOS ), ms) for im, ms in frames]
    keyframes = [im.resize( size, Image.LANCZOS ) for im in keyframes]
    _write( frames, keyframes, os.path.join( OUTDIR, f'{name}_light.gif' ) )
    dark      = {}
    frames    = [(dark.setdefault( id( im ), darken( im ) ), ms) for im, ms in frames]
    _write( frames, [darken( im ) for im in keyframes], os.path.join( OUTDIR, f'{name}_dark.gif' ) )
