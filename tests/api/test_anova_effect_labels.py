'''
Effect labels on two- and three-way ANOVA results.
'''

import numpy as np
import pytest

import spm1d


def _crossover(nsubj=10, Q=101, seed=0):
    '''A 2x3 design whose only effect is an interaction.'''
    q    = np.arange(Q)
    z    = 0 * q
    bump = 2.0 * np.exp( -0.5 * ((q - 55) / 12.0)**2 )
    mu   = np.array( [[-bump, z, bump], [bump, z, -bump]] )
    return spm1d.rng.anova2( nlevels=(2, 3), nsubj=nsubj, Q=Q, fwhm=20,
                             mu=mu, sd=1, seed=seed )


@pytest.fixture
def ff():
    y, A, B = _crossover()
    return spm1d.stats.anova2( y, A, B )


def test_the_labels_come_from_the_design(ff):
    assert ff.effect_labels == ('Main A', 'Main B', 'Interaction A:B')


def test_inference_does_not_lose_them(ff):
    assert ff.inference( 0.05 ).effect_labels == ff.effect_labels


def test_get_effect_labels_agrees(ff):
    assert ff.get_effect_labels() == ff.effect_labels


def test_a_three_way_design_labels_all_seven():
    y, A, B, C = spm1d.rng.anova3( nlevels=(2, 2, 2), nsubj=8, Q=101,
                                   fwhm=20, sd=1, seed=0 )
    labels = spm1d.stats.anova3( y, A, B, C ).inference( 0.05 ).effect_labels
    assert labels == ('Main A', 'Main B', 'Main C', 'Interaction A:B',
                      'Interaction A:C', 'Interaction B:C', 'Interaction A:B:C')


def test_an_effect_can_be_reached_by_name(ff):
    ffi = ff.inference( 0.05 )
    assert ffi['Interaction A:B'] is ffi[2]


def test_an_unknown_name_says_what_is_available(ff):
    with pytest.raises(KeyError) as e:
        ff['Main C']
    assert 'Main A' in str(e.value)


def test_labels_can_be_overridden(ff):
    ff.set_effect_labels( ['group', 'time', 'group x time'] )
    assert ff.effect_labels == ('group', 'time', 'group x time')
    assert ff['time'] is ff[1]
    with pytest.raises(ValueError):
        ff.set_effect_labels( ['too', 'few'] )


def test_plotting_a_list_works_and_titles_every_panel(ff):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    fig = plt.figure()
    try:
        ff.inference( 0.05 ).plot()
        titles = [ax.get_title() for ax in fig.axes]
        assert titles == ['Main A', 'Main B', 'Interaction A:B']
    finally:
        plt.close(fig)


def test_each_label_names_the_effect_it_is_attached_to(ff):
    ffi = ff.inference( 0.05 )
    assert not ffi['Main A'].h0reject
    assert not ffi['Main B'].h0reject
    assert ffi['Interaction A:B'].h0reject


def test_indexing_accepts_the_printed_short_labels():
    rng = np.random.default_rng( 2 )
    A, B = np.repeat( [0, 1, 2], 4 ), np.tile( [0, 1], 6 )
    FF   = spm1d.stats.anova2( rng.standard_normal( 12 ), A, B, cov_model='iid' )
    assert FF['A'] is FF['Main A'] and FF['A:B'] is FF['Interaction A:B']
    assert FF.effect_labels_short == ('A', 'B', 'A:B')
    with pytest.raises( KeyError, match="'C' is not an effect" ):
        FF['C']


def test_long_effect_names_align_in_the_repr():
    rng = np.random.default_rng( 3 )
    A, B = np.repeat( [0, 1], 10 ), np.tile( np.repeat( [0, 1], 5 ), 2 )
    y    = rng.standard_normal( 20 )
    FF   = spm1d.stats.formula( 'y ~ rate * additive', dict( y=y, rate=A, additive=B ) ).inference( 0.05 )
    rows = [ l for l in repr( FF ).splitlines() if ' z=' in l ]
    assert len( rows ) == 3
    assert len( set( l.index( 'z=' ) for l in rows ) ) == 1
