'''
Permutation inference on one effect of a multi-contrast design.
'''

import numpy as np
import pytest
import rft1d

import spm1d


Q = 101


def labels_2rm(nsubj=8):
    A, B, S = [], [], []
    for i in range(nsubj):
        for ia in range(2):
            for ib in range(2):
                A.append(ia); B.append(ib); S.append(i)
    return [np.asarray(v) for v in (A, B, S)]


def labels_3onerm(ns=4):
    A, B, C, S = [], [], [], []
    sid = 0
    for ia in range(2):
        for ib in range(2):
            for _ in range(ns):
                for ic in range(2):
                    A.append(ia); B.append(ib); C.append(ic); S.append(sid)
                sid += 1
    return [np.asarray(v) for v in (A, B, C, S)]


DESIGNS = [('anova2rm', labels_2rm(8)), ('anova3onerm', labels_3onerm(4))]


def _field(L, effect_size=3.0, seed=0):
    '''Null data with a real effect on the first factor, so the PDF is built.'''
    np.random.seed(seed)
    A = L[0]
    y = rft1d.randn1d(A.size, Q, 20.0, pad=True)
    y[A == 1, 40:60] += effect_size
    return y


def _summary(r):
    return (round(float(np.ravel(r.zc)[0]), 12), bool(r.h0reject),
            [round(float(c.p), 12) for c in r.clusters])


@pytest.mark.parametrize('name,L', DESIGNS)
@pytest.mark.parametrize('effect', [0, 1])
def test_1d_per_effect_matches_the_whole_list(name, L, effect):
    f = getattr(spm1d.stats, name)
    y = _field(L)
    np.random.seed(11)
    a = f(y, *L)[effect].inference(0.05, method='perm', nperm=150)
    np.random.seed(11)
    b = f(y, *L).inference(0.05, method='perm', nperm=150)[effect]
    assert _summary(a) == _summary(b)


@pytest.mark.parametrize('name,L', DESIGNS)
def test_1d_per_effect_does_not_raise_when_the_null_is_rejected(name, L):
    f = getattr(spm1d.stats, name)
    y = _field(L, effect_size=5.0)
    r = f(y, *L)[0].inference(0.05, method='perm', nperm=150)
    assert r.h0reject
    assert len(r.clusters) > 0


def test_1d_per_effect_honours_a_search_region():
    L   = labels_2rm(8)
    y   = _field(L)
    roi = np.zeros(Q, bool); roi[30:80] = True
    np.random.seed(5)
    r = spm1d.stats.anova2rm(y, *L)[0].inference(0.05, method='perm',
                                                 nperm=150, roi=roi)
    assert np.isfinite(float(np.ravel(r.zc)[0]))


def test_0d_per_effect_matches_the_whole_list():
    L   = labels_2rm(8)
    rng = np.random.default_rng(0)
    y   = rng.standard_normal(L[0].size)
    y[L[0] == 1] += 2.0
    np.random.seed(7)
    a = spm1d.stats.anova2rm(y, *L)[0].inference(0.05, method='perm', nperm=200)
    np.random.seed(7)
    b = spm1d.stats.anova2rm(y, *L).inference(0.05, method='perm', nperm=200)[0]
    assert float(a.zc) == pytest.approx(float(b.zc), rel=1e-12)
    assert float(a.p)     == pytest.approx(float(b.p),     rel=1e-12)


def test_single_contrast_designs_route_the_old_way():
    np.random.seed(0)
    y = rft1d.randn1d(12, Q, 20.0, pad=True)
    assert spm1d.stats.ttest(y)._perm_effect is None
    g  = np.repeat(np.arange(3), 8)
    yg = rft1d.randn1d(24, Q, 20.0, pad=True)
    assert spm1d.stats.anova1(yg, g, cov_model='iid')._perm_effect is None


def test_each_effect_reports_its_own_index():
    L = labels_2rm(8)
    y = _field(L)
    assert [s._perm_effect for s in spm1d.stats.anova2rm(y, *L)] == [0, 1, 2]


def test_a_disagreeing_permuter_is_refused_rather_than_used():
    from spm1d.prob._perm import permuters as P
    L   = labels_2rm(8)
    y   = _field(L)
    cls = P._PermuterANOVA1DmultiF
    orig = cls.get_test_stat_original

    def wrong(self):
        z = list( orig(self) )
        z[0] = z[0] + 1.0
        return z

    cls.get_test_stat_original = wrong
    try:
        with pytest.raises(RuntimeError, match='different test statistic'):
            spm1d.stats.anova2rm(y, *L)[0].inference(0.05, method='perm', nperm=50)
    finally:
        cls.get_test_stat_original = orig
