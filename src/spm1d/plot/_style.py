
'''
Default plot colors derived from the active matplotlib style (light and dark).
'''

# Copyright (C) 2026  Todd Pataky


#  Importing spm1d must not import matplotlib.


def _luminance(color):
    '''
    Perceived luminance in [0, 1].
    '''
    from matplotlib import colors as mcolors
    try:
        r, g, b = mcolors.to_rgb( color )
    except (ValueError, TypeError):
        return 0.5
    return 0.299 * r + 0.587 * g + 0.114 * b


def background():
    '''Axes background color.'''
    from matplotlib import rcParams
    c = rcParams['axes.facecolor']
    if c in ('none', 'None', None):
        c = rcParams['figure.facecolor']
    return c


def isdark():
    '''True if the active style has a dark background.'''
    return _luminance( background() ) < 0.5


def ink(color=None):
    '''Foreground color (default ``text.color``).'''
    if color is not None:
        return color
    from matplotlib import rcParams
    return rcParams['text.color']


def panel(color=None):
    '''Background color.'''
    return background() if (color is None) else color


def gray(level, color=None):
    '''
    Gray with fixed contrast against the background (e.g., ``0.8`` stays
    ``0.8`` on a light background and becomes ``0.2`` on a dark one).
    '''
    if color is not None:
        return color
    level = float( level )
    return '%.3f' % ((1.0 - level) if isdark() else level)


def accent(color=None, hue='r'):
    '''
    Color such as the red threshold label (lightened if necessary for dark
    backgrounds).
    '''
    if color is not None:
        return color
    if not isdark():
        return hue
    from matplotlib import colors as mcolors
    r, g, b = mcolors.to_rgb( hue )
    f = 0.45                                  # blend toward white
    return (r + (1 - r) * f, g + (1 - g) * f, b + (1 - b) * f)
