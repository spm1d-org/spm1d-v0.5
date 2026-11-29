'''
Plot colors under light and dark styles.
'''

import matplotlib
matplotlib.use('Agg')

import numpy as np
import pytest
from matplotlib import pyplot as plt

import spm1d
from spm1d.plot import _style


@pytest.fixture
def spmi():
    Q, q = 101, np.arange(101)
    bump = 2.0 * np.exp( -0.5 * ((q - 55) / 12.0)**2 )
    y, A = spm1d.rng.anova1( nlevels=2, nsubj=12, Q=Q, fwhm=20,
                             mu=[0 * q, bump], sd=1, seed=5 )
    return spm1d.stats.ttest2( y[A == 0], y[A == 1] ).inference( 0.05 )


def test_ink_is_the_foreground_not_the_line_cycle():
    assert _style.ink() == 'black'
    with plt.style.context('dark_background'):
        assert _style.ink() == 'white'


def test_grey_keeps_its_distance_from_the_background():
    assert _style.gray(0.8) == '0.800'
    with plt.style.context('dark_background'):
        assert _style.gray(0.8) == '0.200'


def test_panel_is_the_canvas():
    assert _style.panel() == 'white'
    with plt.style.context('dark_background'):
        assert _style.panel() == 'black'


def test_an_accent_keeps_its_hue_and_gains_contrast():
    assert _style.accent() == 'r'
    with plt.style.context('dark_background'):
        r, g, b = _style.accent()
        assert r > 0.9 and g > 0.3 and b > 0.3        # lightened, still red


@pytest.mark.parametrize('fn,args', [(_style.ink, ()), (_style.panel, ()),
                                     (_style.accent, ())])
def test_an_explicit_colour_always_wins(fn, args):
    with plt.style.context('dark_background'):
        assert fn('#123456', *args) == '#123456'


@pytest.mark.parametrize('bad', ['not-a-color', None, object()])
def test_an_unreadable_colour_is_treated_as_mid_grey(bad):
    assert _style._luminance(bad) == 0.5


def _field_color(ax, Q):
    for ln in ax.lines:
        if len( ln.get_xdata() ) == Q:
            return ln.get_color()
    raise AssertionError('the field was not drawn')


def test_the_default_style_is_unchanged(spmi):
    fig, ax = plt.subplots()
    try:
        spmi.plot( ax=ax )
        assert matplotlib.colors.to_hex( _field_color(ax, 101) ) == '#000000'
    finally:
        plt.close(fig)


def test_a_dark_style_carries_the_field_with_it(spmi):
    with plt.style.context('dark_background'):
        fig, ax = plt.subplots()
        try:
            spmi.plot( ax=ax )
            assert matplotlib.colors.to_hex( _field_color(ax, 101) ) == '#ffffff'
        finally:
            plt.close(fig)


def test_a_caller_colour_survives_a_dark_style(spmi):
    with plt.style.context('dark_background'):
        fig, ax = plt.subplots()
        try:
            spmi.plot( ax=ax, color='#ff00ff' )
            assert matplotlib.colors.to_hex( _field_color(ax, 101) ) == '#ff00ff'
        finally:
            plt.close(fig)


def test_the_threshold_follows_too(spmi):
    with plt.style.context('dark_background'):
        fig, ax = plt.subplots()
        try:
            spmi.plot( ax=ax )
            short = [ln for ln in ax.lines if len(ln.get_xdata()) != 101]
            assert short, 'no threshold or datum line drawn'
            hexes = { matplotlib.colors.to_hex(ln.get_color()) for ln in short }
            assert '#000000' not in hexes
        finally:
            plt.close(fig)
