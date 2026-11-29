'''
The permutation null describes the statistic being tested.
'''

import numpy as np
import pytest
import rft1d

import spm1d
from spm1d.prob._perm.permuters import get_permuter
from spm1d._results._base import perm_args


Q = 101


def _y(dim, J, seed=0):
    if dim == 0:
        return np.random.RandomState(seed).randn(J)
    np.random.seed(seed)
    return rft1d.randn1d(J, Q, 20.0, pad=True)


def _cases(dim):
    y20 = _y(dim, 20)
    x20 = np.arange(20, dtype=float)
    y24 = _y(dim, 24, seed=1)
    A3  = np.repeat(np.arange(3), 8)
    S8  = np.tile(np.arange(8), 3)
    A2  = np.array([0] * 12 + [1] * 12)
    B2  = np.tile([0, 1], 12)
    return [
        ('ttest',        lambda: spm1d.stats.ttest(y20)),
        ('ttest2',       lambda: spm1d.stats.ttest2(y20[:10], y20[10:], cov_model='iid')),
        ('ttest2_unstr', lambda: spm1d.stats.ttest2(y20[:7] * 3.0, y20[7:])),
        ('anova1_unstr', lambda: spm1d.stats.anova1(y24 * np.where(A3 == 1, 3.0, 1.0)[:, None] if y24.ndim == 2 else y24 * np.where(A3 == 1, 3.0, 1.0), A3)),
        ('ttest_paired', lambda: spm1d.stats.ttest_paired(y20[:10], y20[10:])),
        ('regress',      lambda: spm1d.stats.regress(y20, x20)),
        ('anova1',       lambda: spm1d.stats.anova1(y24, A3, cov_model='iid')),
        ('anova1rm',     lambda: spm1d.stats.anova1rm(y24, A3, S8, cov_model='iid')),
        ('anova2',       lambda: spm1d.stats.anova2(y24, A2, B2, cov_model='iid')),
    ]


def _permuter_stat(spm):
    from spm1d.prob._perm import build_permuter
    from spm1d._results._base import check_perm_applicable
    cls  = get_permuter( spm._testname, spm.dim )
    args = perm_args( spm )
    p    = build_permuter( cls, args, spm.dim, None, check_perm_applicable(spm) )
    zz   = p.get_test_stat_original()
    zz   = zz if isinstance(zz, (list, tuple)) else [zz]
    return [np.ma.filled(np.ma.asarray(v, dtype=float), np.nan).ravel() for v in zz]


def _fit_stat(spm):
    spm = spm if isinstance(spm, (list, tuple)) else [spm]
    return [np.asarray(s.z, dtype=float).ravel() for s in spm]


@pytest.mark.parametrize('dim', [0, 1])
@pytest.mark.parametrize('name', [c[0] for c in _cases(0)])
def test_the_null_is_built_from_the_statistic_being_tested(dim, name):
    fn   = dict(_cases(dim))[name]
    spm  = fn()
    zfit = _fit_stat(spm)
    zper = _permuter_stat( spm if not isinstance(spm, (list, tuple)) else spm[0] )
    assert len(zfit) == len(zper), \
        '%s: the permuter returned %d statistics for %d effects' \
        % (name, len(zper), len(zfit))
    scale = max((np.abs(a).max() for a in zfit), default=1.0) or 1.0
    d     = max(np.abs(a - b).max()  for a, b in zip(zfit, zper))
    assert d / scale < 1e-10, \
        ('%s (%dD): the permutation null is built from a different statistic '
         'than the one reported;  max |dz| = %.3e, relative %.3e'
         % (name, dim, d, d / scale))


def test_this_test_can_fail():
    from spm1d.prob._perm import calculators as C
    y    = _y(0, 20)
    spm  = spm1d.stats.ttest2(y[:10], y[10:], cov_model='iid')
    zfit = _fit_stat(spm)[0]
    orig = C.CalculatorTtest2.get_test_stat
    C.CalculatorTtest2.get_test_stat = \
        lambda self, *a, **k: np.asarray( orig(self, *a, **k) ) * 1.01
    try:
        zper = _permuter_stat(spm)[0]
    finally:
        C.CalculatorTtest2.get_test_stat = orig
    d = np.abs(zfit - zper).max() / (np.abs(zfit).max() or 1.0)
    assert d > 1e-10, 'the sabotaged calculator was not detected'


def test_cca_tolerates_an_offset_covariate():
    Y  = np.random.RandomState(0).randn(20, 2)
    x  = np.arange(20, dtype=float)
    z0 = float( np.ravel( spm1d.stats.cca(Y, x).z )[0] )
    z1 = float( np.ravel( spm1d.stats.cca(Y, 1.7683e9 + x).z )[0] )
    assert z1 == pytest.approx(z0, rel=1e-7)


def test_cca_refuses_a_constant_covariate():
    Y = np.random.RandomState(0).randn(20, 2)
    from spm1d.exceptions import SPM1DError
    with pytest.raises(SPM1DError):
        spm1d.stats.cca(Y, np.ones(20))
