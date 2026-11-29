'''
Equal-variance diagnostics.
'''

import numpy as np
import pytest
import rft1d
import scipy.stats
import spm1d
from spm1d.stats._diag import eqvar
from spm1d.exceptions import SPM1DError, SPM1DDeprecationWarning


rng = np.random.default_rng(0)


def test_bartlett_matches_scipy():
    y = rng.normal(size=30) * np.repeat([1.0, 2.0, 3.0], 10)
    A = np.repeat([0, 1, 2], 10)
    r = eqvar._bartlett_cells(y, (A,))
    s = scipy.stats.bartlett(y[A == 0], y[A == 1], y[A == 2])
    assert np.isclose(r.z, s.statistic) and np.isclose(r.p, s.pvalue) and r.df == (1, 2)
    y0, y1 = rng.normal(size=8), 2 * rng.normal(size=14)
    assert np.isclose(eqvar._bartlett_cells(np.r_[y0, y1], (np.r_[np.zeros(8), np.ones(14)],)).z, scipy.stats.bartlett(y0, y1).statistic)
    assert np.isclose(spm1d.stats.ttest2(y1, y0).test_eqvar().z, scipy.stats.bartlett(y0, y1).statistic)


def test_two_way_cells_and_ancova_residuals():
    A, B = np.repeat([0, 1, 2], 8), np.tile([0, 1], 12)
    y    = rng.normal(size=24)
    r    = eqvar._bartlett_cells(y, (A, B))
    cells = [y[(A == a) & (B == b)] for a in range(3) for b in range(2)]
    assert np.isclose(r.z, scipy.stats.bartlett(*cells).statistic) and r.df == (1, 5)
    assert spm1d.stats.anova2(y, A, B, cov_model='iid').test_eqvar().df == (1, 5)
    x  = rng.normal(size=24)
    yx = y + 2 * x
    ra = eqvar._bartlett_cells(yx, (A,), x)
    assert np.isclose(spm1d.stats.ancova(yx, A, x).test_eqvar().z, ra.z)
    ss, nu = [], []
    for a in range(3):
        m  = A == a
        X  = np.column_stack([np.ones(m.sum()), x[m] - x[m].mean()])
        rr = yx[m] - X @ np.linalg.lstsq(X, yx[m], rcond=None)[0]
        ss.append((rr**2).sum() / (m.sum() - 2));  nu.append(m.sum() - 2)
    ss, nu = np.array(ss), np.array(nu, float)
    T = nu.sum() * np.log((nu * ss).sum() / nu.sum()) - (nu * np.log(ss)).sum()
    C = 1 + ((1 / nu).sum() - 1 / nu.sum()) / 6
    assert np.isclose(ra.z, T / C)


def test_boxm_matches_textbook_formula():
    n, k = 15, 3
    X0 = rng.multivariate_normal(np.zeros(k), np.eye(k), size=n)
    X1 = rng.multivariate_normal(np.zeros(k), 2 * np.eye(k) + 1, size=n)
    y  = np.r_[X0.ravel(), X1.ravel()]
    S  = np.repeat(np.arange(2 * n), k);  B = np.tile(np.arange(k), 2 * n);  A = np.repeat([0, 1], n * k)
    r  = eqvar._boxm_mixed(y, (A,), (B,), S)
    S0, S1, nu = np.cov(X0.T), np.cov(X1.T), n - 1
    Sp = (S0 + S1) / 2
    M  = 2 * nu * np.linalg.slogdet(Sp)[1] - nu * (np.linalg.slogdet(S0)[1] + np.linalg.slogdet(S1)[1])
    c  = (2 / nu - 1 / (2 * nu)) * (2 * k * k + 3 * k - 1) / (6 * (k + 1))
    assert np.isclose(r.z, (1 - c) * M) and r.df == (1, 6)
    assert np.isclose(spm1d.stats.anova2onerm(y, A, B, S).test_eqvar().z, r.z)
    with pytest.raises(SPM1DError, match='more subjects'):
        eqvar._boxm_mixed(y[: 2 * k * 3], (A[: 2 * k * 3] * 0 + np.repeat([0, 1], k * 3),), (B[: 2 * k * 3],), S[: 2 * k * 3])


def test_designs_without_groups_are_refused():
    y = rng.normal(size=30);  A = np.repeat([0, 1, 2], 10);  S = np.tile(np.arange(10), 3)
    for spm in (spm1d.stats.ttest(y), spm1d.stats.anova1rm(y, A, S), spm1d.stats.regress(y, rng.normal(size=30))):
        with pytest.raises(SPM1DError, match='no between-subject groups'):
            spm.test_eqvar()


def test_1d_fields_and_rates():
    A  = np.repeat([0, 1, 2], 10)
    y  = rft1d.randn1d(30, 101, 15, pad=True)
    r  = spm1d.stats.anova1(y, A).test_eqvar()
    assert r.z.shape == (101,) and r.p_point.shape == (101,) and np.isfinite(r.fwhm)
    assert np.isclose(r.z[40], scipy.stats.bartlett(*[y[A == a, 40] for a in range(3)]).statistic)
    y[A == 2] *= 3
    assert spm1d.stats.anova1(y, A).test_eqvar().p < 0.05


def test_normality_rename():
    t = spm1d.stats.ttest2(rng.normal(size=(8, 41)), rng.normal(size=(8, 41)))
    a = t.test_normality()
    with pytest.warns(SPM1DDeprecationWarning):
        b = t.normality_test()
    assert np.allclose(a.z, b.z)
    FF = spm1d.stats.anova2(rng.normal(size=24), np.repeat([0, 1, 2], 8), np.tile([0, 1], 12), cov_model='iid')
    FF.test_normality()
    with pytest.warns(SPM1DDeprecationWarning):
        FF.normality_test()
