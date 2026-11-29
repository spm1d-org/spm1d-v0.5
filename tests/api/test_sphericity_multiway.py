'''
Mauchly's test for multi-factor repeated-measures designs.
'''

import itertools
import numpy as np
import pytest
import rft1d
import spm1d
from spm1d.stats._diag import spher
from spm1d.exceptions import SPM1DError


def _anova2rm(y, A, B, S):       return spher._test_effects(y, [A, B], ['A', 'B'], S)
def _anova3rm(y, A, B, C, S):    return spher._test_effects(y, [A, B, C], ['A', 'B', 'C'], S)
def _anova2onerm(y, A, B, S):    return spher._test_effects(y, [B], ['B'], S, [A])
def _anova3onerm(y, A, B, C, S): return spher._test_effects(y, [C], ['C'], S, [A, B])
def _anova3tworm(y, A, B, C, S): return spher._test_effects(y, [B, C], ['B', 'C'], S, [A])


def _long(n, levels, seed=0, Q=None):
    rng   = np.random.default_rng(seed)
    cells = int(np.prod(levels))
    sd    = np.linspace(0.5, 2.0, cells)
    cov   = np.outer(sd, sd) * 0.4 + np.diag(sd**2) * 0.6
    rows, Y = [], []
    for s in range(n):
        x = rng.multivariate_normal(np.zeros(cells), cov) if Q is None else \
            rng.multivariate_normal(np.zeros(cells), cov, size=Q).T * 0 + np.linalg.cholesky(cov) @ rft1d.randn1d(cells, Q, 15, pad=True)
        for j, combo in enumerate(itertools.product(*[range(k) for k in levels])):
            rows.append((s,) + combo)
            Y.append(x[j])
    rows = np.array(rows)
    return np.array(Y), [rows[:, 1 + i] for i in range(len(levels))], rows[:, 0]


def test_main_effect_equals_one_way_on_marginal_means():
    y, (A, B), S = _long(14, (3, 4), seed=1)
    r = _anova2rm(y, A, B, S)
    assert r.effects == ['A', 'B', 'A:B']
    for fac, other, name in ((A, B, 'A'), (B, A, 'B')):
        subj, lev = np.unique(S), np.unique(fac)
        ybar = np.array([[y[(fac == a) & (S == s)].mean() for s in subj] for a in lev]).ravel()
        AA, SS = np.repeat(lev, subj.size), np.tile(subj, lev.size)
        assert np.isclose(r[name].z, spher.mauchly1(ybar, AA, SS).z)
        assert r[name].df == (1, spher._mauchly_df(lev.size))
    assert r['A:B'].df == (1, 6 * 7 / 2 - 1)      # p = (3-1)(4-1) = 6


def test_interaction_with_two_level_factor_equals_one_way_on_differences():
    y, (A, B), S = _long(15, (2, 4), seed=2)
    r = _anova2rm(y, A, B, S)
    assert r.effects == ['B', 'A:B']               # A has one contrast:  omitted
    subj, lev = np.unique(S), np.unique(B)
    d  = np.array([[y[(A == 1) & (B == b) & (S == s)][0] - y[(A == 0) & (B == b) & (S == s)][0] for s in subj] for b in lev]).ravel()
    BB, SS = np.repeat(lev, subj.size), np.tile(subj, lev.size)
    assert np.isclose(r['A:B'].z, spher.mauchly1(d, BB, SS).z)


def test_mixed_designs_with_one_group_equal_all_within():
    y, (A, B), S = _long(12, (3, 3), seed=3)
    G  = np.zeros_like(A)
    rm = _anova2rm(y, A, B, S)
    mx = _anova3tworm(y, G, A, B, S)
    assert mx.effects == ['B', 'C', 'B:C']
    assert np.allclose([x.z for x in rm], [x.z for x in mx])
    m   = B == 0                                   # one observation per subject per A level
    one = _anova2onerm(y[m], G[m], A[m], S[m])
    assert one.effects == ['B'] and np.isclose(one['B'].z, spher.mauchly1(y[m], A[m], S[m]).z)
    two = _anova3onerm(y[m], G[m], G[m], A[m], S[m])
    assert two.effects == ['C'] and np.isclose(two['C'].z, one['B'].z)


def test_pooled_covariance_uses_group_degrees_of_freedom():
    y, (B,), S = _long(16, (4,), seed=4)
    G  = S % 2
    r  = _anova2onerm(y, G, B, S)
    subj = np.unique(S)
    x    = np.array([[y[(B == b) & (S == s)][0] for b in range(4)] for s in subj])
    g    = np.array([G[S == s][0] for s in subj])
    Sp   = sum((np.sum(g == k) - 1) * np.cov(x[g == k].T) for k in (0, 1)) / (subj.size - 2)
    C    = spher._contrast_basis(4)
    lam  = np.linalg.eigvalsh(C.T @ Sp @ C)
    W    = np.prod(lam) / lam.mean()**3
    x2   = -((subj.size - 2) - (2 * 9 + 3 + 2) / 18) * np.log(W)
    assert np.isclose(r['B'].z, x2)


def test_trivial_designs_are_refused():
    y, (A, B), S = _long(10, (2, 2), seed=5)
    with pytest.raises(SPM1DError, match='trivially'):
        _anova2rm(y, A, B, S)


def test_three_way_effects_and_list_method():
    y, (A, B, C), S = _long(12, (3, 2, 3), seed=6)
    r = _anova3rm(y, A, B, C, S)
    assert r.effects == ['A', 'C', 'A:B', 'A:C', 'B:C', 'A:B:C']
    FF = spm1d.stats.anova3rm(y, A, B, C, S)
    rr = FF.test_sphericity()
    assert rr.effects == r.effects and np.allclose([a.z for a in r], [b.z for b in rr])
    assert np.allclose(FF[0].test_sphericity()['A:B:C'].z, r['A:B:C'].z)


def test_1d_path_runs_and_reports_fields():
    y, (A, B), S = _long(10, (3, 3), seed=7, Q=41)
    r = _anova2rm(y, A, B, S)
    for x in r:
        assert x.z.shape == (41,) and x.p_point.shape == (41,) and np.isfinite(x.fwhm) and 0 <= x.p <= 1
    FF = spm1d.stats.anova2rm(y, A, B, S)
    assert np.allclose(FF.test_sphericity()['A:B'].z, r['A:B'].z)


def test_an_unknown_effect_name_is_an_spm1d_key_error():
    from spm1d.exceptions import SPM1DKeyError
    y, (A, B), S = _long(10, (3, 3), seed=8)
    r = _anova2rm(y, A, B, S)
    with pytest.raises(SPM1DKeyError, match="\"AB\" is not a within-subject effect") as e:
        r['AB']
    assert "'A:B'" in str(e.value)


def test_the_spm_method_keys_the_effects_by_the_designs_factor_names():
    y, (A, B), S = _long(10, (3, 3), seed=9)
    assert spm1d.stats.anova2rm(y, A, B, S).test_sphericity().effects == ['A', 'B', 'A:B']
    y3, (A3, B3, C3), S3 = _long(12, (3, 2, 3), seed=6)
    r3 = spm1d.stats.anova3rm(y3, A3, B3, C3, S3).test_sphericity()
    assert r3.effects == ['A', 'C', 'A:B', 'A:C', 'B:C', 'A:B:C'] and [x.effect for x in r3] == r3.effects
