'''
p value strings in figure labels.
'''

import numpy as np
import pytest

import spm1d
from spm1d.util._str import p2string, plist2string


@pytest.mark.parametrize('p', [0.0, 1e-9, 1e-4, 0.00049])
def test_a_small_p_is_written_once_with_a_header(p):
    s = p2string(p, header=True)
    assert s == 'p < 0.001'
    assert '<<' not in s
    assert s.count('<') == 1


@pytest.mark.parametrize('p', [0.0005, 0.03, 0.5, 1.0])
def test_an_ordinary_p_keeps_its_value(p):
    assert p2string(p, header=True) == 'p = %.3f' % p


def test_without_a_header_the_relation_has_nowhere_else_to_go():
    assert p2string(1e-9) == '<0.001'
    assert p2string(0.03) == '0.030'


def test_none_is_allowed_only_when_asked_for():
    assert p2string(None, allow_none=True) == 'None'
    assert p2string(None, allow_none=True, header=True) == 'p = None'
    with pytest.raises(TypeError):
        p2string(None)


def test_a_list_of_p_values_is_unaffected():
    assert plist2string([1e-9, 0.03]) == '[<0.001, 0.030]'


def test_the_label_a_figure_would_carry():
    Q, q = 101, np.arange(101)
    bump = 2.0 * np.exp( -0.5 * ((q - 55) / 12.0)**2 )
    y, A = spm1d.rng.anova1( nlevels=2, nsubj=12, Q=Q, fwhm=20,
                             mu=[0 * q, bump], sd=1, seed=5 )
    spmi = spm1d.stats.ttest2( y[A == 0], y[A == 1] ).inference( 0.05 )
    assert spmi.h0reject
    label = p2string( spmi.clusters[0].p, header=True )
    assert label == 'p < 0.001'
