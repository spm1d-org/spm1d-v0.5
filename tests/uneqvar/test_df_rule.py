'''
Degrees of freedom of the two-sample t statistic.
'''

import numpy as np
import pytest
import rft1d
from scipy import stats

import spm1d


Q      = 101
SHAPES = [(12, 12, 1.0), (12, 12, 4.0), (16, 8, 3.0),
          (8, 16, 3.0), (20, 5, 4.0), (30, 10, 2.0)]
BALANCED = [s for s in SHAPES if s[0] == s[1]]


@pytest.fixture(autouse=True)
def _restore_settings():
    '''Restore the compatibility setting after each test.'''
    was = spm1d.settings.spm12_on
    yield
    spm1d.settings.enable_spm12_compatibility(was)


def _data(n0, n1, sd1, seed=0):
    rng = np.random.default_rng(seed)
    return rng.standard_normal(n0), rng.standard_normal(n1) * sd1


def _df(spm):
    return float(np.ravel(spm.df)[-1])


@pytest.mark.parametrize('n0,n1,sd1', SHAPES)
@pytest.mark.parametrize('seed', range(3))
def test_0d_df_is_welch(n0, n1, sd1, seed):
    y0, y1 = _data(n0, n1, sd1, seed)
    spm    = spm1d.stats.ttest2(y0, y1, cov_model='unstructured')
    assert spm.fit.df_rule == 'welch'
    assert _df(spm) == pytest.approx(
        stats.ttest_ind(y0, y1, equal_var=False).df, rel=1e-10)


def test_0d_iid_is_untouched():
    y0, y1 = _data(12, 8, 3.0)
    spm    = spm1d.stats.ttest2(y0, y1, cov_model='iid')
    assert spm.fit.df_rule is None
    assert _df(spm) == 18                      # n0 + n1 - 2, exactly


@pytest.mark.parametrize('n0,n1,sd1', SHAPES)
def test_compatibility_mode_restores_the_field_rule(n0, n1, sd1):
    y0, y1 = _data(n0, n1, sd1)
    spm1d.settings.enable_spm12_compatibility(True)
    spm = spm1d.stats.ttest2(y0, y1, cov_model='unstructured')
    assert spm.fit.df_rule == 'residual field'


@pytest.mark.parametrize('n0,n1,sd1', BALANCED)
def test_the_two_rules_agree_on_balanced_designs(n0, n1, sd1):
    y0, y1 = _data(n0, n1, sd1)
    spm1d.settings.enable_spm12_compatibility(False)
    a = _df(spm1d.stats.ttest2(y0, y1, cov_model='unstructured'))
    spm1d.settings.enable_spm12_compatibility(True)
    b = _df(spm1d.stats.ttest2(y0, y1, cov_model='unstructured'))
    assert a == pytest.approx(b, rel=1e-10)


def test_the_two_rules_differ_when_unbalanced():
    y0, y1 = _data(20, 5, 4.0)
    spm1d.settings.enable_spm12_compatibility(False)
    a = _df(spm1d.stats.ttest2(y0, y1, cov_model='unstructured'))
    spm1d.settings.enable_spm12_compatibility(True)
    b = _df(spm1d.stats.ttest2(y0, y1, cov_model='unstructured'))
    assert b > a * 1.2                         # the field rule is the larger


def test_switch_defaults_off_and_round_trips():
    assert spm1d.settings.spm12_on is False
    spm1d.settings.enable_spm12_compatibility(True)
    assert spm1d.settings.spm12_on is True
    spm1d.settings.enable_spm12_compatibility(False)
    assert spm1d.settings.spm12_on is False


@pytest.mark.parametrize('spm12', [False, True])
def test_1d_uses_the_field_rule_under_either_setting(spm12):
    np.random.seed(0)
    y0 = rft1d.randn1d(20, Q, 20.0, pad=True)
    y1 = rft1d.randn1d(5, Q, 20.0, pad=True) * 4
    spm1d.settings.enable_spm12_compatibility(spm12)
    spm = spm1d.stats.ttest2(y0, y1, cov_model='unstructured')
    assert spm.fit.df_rule == 'residual field'


def test_1d_df_moves_with_the_switch_through_the_pooling():
    np.random.seed(1)
    y0 = rft1d.randn1d(16, Q, 20.0, pad=True)
    y1 = rft1d.randn1d(8, Q, 20.0, pad=True) * 3
    spm1d.settings.enable_spm12_compatibility(False)
    a = _df(spm1d.stats.ttest2(y0, y1, cov_model='unstructured'))
    spm1d.settings.enable_spm12_compatibility(True)
    b = _df(spm1d.stats.ttest2(y0, y1, cov_model='unstructured'))
    spm1d.settings.enable_spm12_compatibility(False)
    assert b > a
    assert a == pytest.approx(b, rel=0.2)       # a modest difference, not a different rule


def test_1d_pooling_is_unbiased_for_the_variance_ratio():
    np.random.seed(2)
    r, r12 = [], []
    for _ in range(60):
        y0 = rft1d.randn1d(6, Q, 20.0, pad=True) * 2.0
        y1 = rft1d.randn1d(18, Q, 20.0, pad=True)
        for flag, out in ((False, r), (True, r12)):
            spm1d.settings.enable_spm12_compatibility(flag)
            spm = spm1d.stats.ttest2(y0, y1, cov_model='unstructured')
            spm.z
            v   = np.diag(spm.fit.V)
            out.append(v[:6].mean() / v[6:].mean())
    spm1d.settings.enable_spm12_compatibility(False)
    assert np.median(r12) < np.median(r)
    assert abs(np.median(r) - 4.0) < abs(np.median(r12) - 4.0)


def test_a_three_group_glm_keeps_the_field_rule_rather_than_raising():
    rng = np.random.default_rng(0)
    X   = np.zeros((12, 3))
    X[:4, 0] = X[4:8, 1] = X[8:, 2] = 1
    QQ  = [np.diag((X[:, j] == 1).astype(float))  for j in range(3)]
    spm = spm1d.stats.glm(rng.standard_normal(12), X, np.array([1., -1., 0.]), QQ=QQ)
    assert spm.fit.df_rule == 'residual field'
    assert _df(spm) > 0


def test_welch_is_declined_when_a_group_has_one_observation():
    rng = np.random.default_rng(0)
    X   = np.zeros((12, 2))
    X[:11, 0] = X[11:, 1] = 1
    QQ  = [np.diag((X[:, j] == 1).astype(float))  for j in range(2)]
    spm = spm1d.stats.glm(rng.standard_normal(12), X, np.array([1., -1.]), QQ=QQ)
    assert spm.fit.df_rule == 'residual field'
    assert np.isfinite(_df(spm))
