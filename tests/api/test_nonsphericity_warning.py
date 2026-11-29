'''
The small-sample non-sphericity warning.
'''

import warnings

import numpy as np
import pytest

import spm1d
from spm1d.exceptions import SPM1DNonSphericityWarning
from spm1d.stats._glm.ui import _check_nonsphericity, NSUBJ_WARN_MAX


def _data(k, nsubj, Q=21, seed=0):
    np.random.seed(seed)
    A = np.tile( np.arange(k), nsubj )
    S = np.repeat( np.arange(nsubj), k )
    y = np.random.randn( nsubj * k, Q )
    return y, A, S


def _caught(fn):
    spm1d.settings.reset_warnings()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        fn()
    return [x for x in w if issubclass(x.category, SPM1DNonSphericityWarning)]


class _Factor:
    def __init__(self, name, nlevels):
        self.name, self.nlevels = name, nlevels

class _Design:
    isrm = True
    def __init__(self, k, nsubj):
        self.factors = [_Factor('A', k), _Factor('SUBJ', nsubj)]
        self.df0list = [(k - 1, (k - 1) * (nsubj - 1))]

class _SPM:
    def __init__(self, df1):
        self.df = (df1, 8.0)


def _fires(k, nsubj, df1, cov_model='unstructured'):
    return bool( _caught( lambda: _check_nonsphericity(
        _Design(k, nsubj), cov_model, _SPM(df1) ) ) )


def test_warns_on_five_subjects():
    y, A, S = _data(3, 5)
    w = _caught( lambda: spm1d.stats.anova1rm(y, A, S, cov_model='unstructured') )
    assert len(w) == 1


def test_silent_without_a_correction():
    y, A, S = _data(3, 5)
    assert _caught( lambda: spm1d.stats.anova1rm(y, A, S, cov_model='iid') ) == []


def test_silent_above_the_threshold():
    y, A, S = _data(3, NSUBJ_WARN_MAX + 5)
    assert _caught( lambda: spm1d.stats.anova1rm(y, A, S, cov_model='unstructured') ) == []


def test_silent_on_a_between_subject_design():
    np.random.seed(0)
    y0, y1 = np.random.randn(5, 21), np.random.randn(5, 21)
    assert _caught( lambda: spm1d.stats.ttest2(y0, y1, cov_model='unstructured') ) == []


@pytest.mark.parametrize('k,df1,expected', [
    (3, 2.00, True),    # epsilon 1.000
    (3, 1.60, True),    # epsilon 0.800
    (3, 1.00, False),   # epsilon 0.500 -- the clamp, where the rate is nominal
    (4, 1.20, True),    # epsilon 0.400
    (4, 1.00, False),   # epsilon 0.333 -- the clamp again, at a different k
])
def test_bound_is_one_over_df1_nominal(k, df1, expected):
    assert _fires(k, 5, df1) is expected


def test_message_names_the_epsilon_and_claims_no_direction():
    w = _caught( lambda: _check_nonsphericity(
        _Design(3, 5), 'unstructured', _SPM(1.60) ) )
    msg = str( w[0].message )
    assert '0.80' in msg
    assert '5 subjects' in msg
    assert 'documentation' in msg
    for word in ('conservative', 'liberal', 'not in doubt'):
        assert word not in msg.lower()


def test_emitted_once_per_process():
    y, A, S = _data(3, 5)
    def run():
        for _ in range(25):
            spm1d.stats.anova1rm(y, A, S, cov_model='unstructured')
    assert len( _caught(run) ) == 1


def test_suppressible():
    y, A, S = _data(3, 5)
    spm1d.settings.enable_warnings( False )
    try:
        w = _caught( lambda: spm1d.stats.anova1rm(y, A, S, cov_model='unstructured') )
    finally:
        spm1d.settings.enable_warnings( True )
    assert w == []
