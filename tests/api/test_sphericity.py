'''
The 1D sphericity test.
'''

import numpy as np
import pytest

import spm1d
from spm1d.stats._diag import spher
from spm1d.stats._diag.spher import _fwhm_bartlett, _mauchly_teststat

K, Q, FWHM = 3, 101, 20.0


def _data(n, dim=1, seed=0, cov=None):
    kw = dict(Q=Q, fwhm=FWHM) if dim == 1 else {}
    if cov is not None:
        kw['cov'] = cov
    return spm1d.rng.ANOVA1RM(K, nsubj=n, seed=seed, **kw).random().astuple()


def test_fwhm_bartlett_recovers_a_known_smoothness():
    import rft1d
    np.random.seed(0)
    est = [_fwhm_bartlett(rft1d.randn1d(1, 501, 15.0, pad=True).ravel())
           for _ in range(60)]
    assert 12 < np.median(est) < 18


def test_fwhm_bartlett_is_far_below_the_residual_smoothness():
    y, A, S = _data(10)
    uA = np.unique(A)
    x  = np.dstack([y[A == a] for a in uA])
    x2 = np.asarray([_mauchly_teststat(x[:, q]) for q in range(Q)])
    w_bartlett = _fwhm_bartlett(x2)
    w_residual = spm1d.stats.anova1rm(y, A, S, cov_model='iid').fwhm
    assert w_bartlett < 0.75 * w_residual


def test_degenerate_fields_do_not_raise():
    assert np.isinf( _fwhm_bartlett(np.ones(50)) )       # zero variance


def test_1d_reports_the_bartlett_smoothness():
    y, A, S = _data(10)
    res = spm1d.stats.anova1rm(y, A, S).test_sphericity()
    assert res.fwhm is not None
    assert 0 < res.fwhm < FWHM


def test_0d_has_no_field_correction():
    y, A, S = _data(10, dim=0)
    res = spm1d.stats.anova1rm(y, A, S).test_sphericity()
    assert getattr(res, 'fwhm', None) is None
    assert 0 < res.p <= 1


@pytest.mark.parametrize('dim', [0, 1])
def test_severe_non_sphericity_is_detected(dim):
    cov = np.array([[1, .1, .2], [.1, 1, .9], [.2, .9, 1.]])
    y, A, S = _data(10, dim=dim, cov=cov)
    assert spm1d.stats.anova1rm(y, A, S).test_sphericity().p < 0.01


@pytest.mark.parametrize('dim', [0, 1])
def test_sphericity_is_not_rejected_on_spherical_data(dim):
    y, A, S = _data(10, dim=dim)
    assert spm1d.stats.anova1rm(y, A, S).test_sphericity().p > 0.05


def test_1d_false_positive_rate_is_near_nominal():
    g = spm1d.rng.ANOVA1RM(K, nsubj=10, Q=Q, fwhm=FWHM, seed=11)
    n_reject = 0
    for _ in range(200):
        y, A, S = g.random().astuple()
        n_reject += int( spher.mauchly1(y, A, S).p < 0.05 )
    assert n_reject / 200 < 0.10


def test_1d_warns_below_the_minimum_subject_count():
    import warnings as _w
    y, A, S = _data(5)
    with _w.catch_warnings(record=True) as caught:
        _w.simplefilter('always')
        spm1d.stats.anova1rm(y, A, S).test_sphericity()
    assert any('caution' in str(c.message) for c in caught)


@pytest.mark.parametrize('n', [8, 12])
def test_1d_does_not_warn_at_or_above_the_minimum(n):
    import warnings as _w
    y, A, S = _data(n)
    with _w.catch_warnings(record=True) as caught:
        _w.simplefilter('always')
        spm1d.stats.anova1rm(y, A, S).test_sphericity()
    assert not any('caution' in str(c.message) for c in caught)


def test_0d_never_warns():
    import warnings as _w
    y, A, S = _data(5, dim=0)
    with _w.catch_warnings(record=True) as caught:
        _w.simplefilter('always')
        spm1d.stats.anova1rm(y, A, S).test_sphericity()
    assert not any('caution' in str(c.message) for c in caught)


def test_sphericity_function_has_a_docstring():
    assert (spher.mauchly1.__doc__ or '').strip()


def _compound_symmetry(k, rho):
    return (1 - rho) * np.eye(k) + rho * np.ones((k, k))


def test_mauchly_holds_its_rate_under_compound_symmetry():
    n_reject = 0
    for seed in range(200):
        y, A, S = _data(12, dim=0, seed=seed, cov=_compound_symmetry(K, 0.7))
        n_reject += int( spher.mauchly1(y, A, S).p < 0.05 )
    assert n_reject / 200 < 0.10


def test_mauchly_matches_the_textbook_formula():
    from scipy import stats
    y, A, S = _data(12, dim=0, seed=3)
    M  = np.array([[y[(S == s) & (A == a)][0] for a in np.unique(A)] for s in np.unique(S)])
    n, k = M.shape
    C  = np.linalg.qr(np.eye(k) - 1 / k)[0][:, :k - 1]
    Sc = C.T @ np.cov(M.T, ddof=1) @ C
    W  = np.linalg.det(Sc) / (np.trace(Sc) / (k - 1)) ** (k - 1)
    p  = k - 1
    x2 = -(n - 1 - (2 * p**2 + p + 2) / (6 * p)) * np.log(W)
    df = p * (p + 1) / 2 - 1
    r  = spher.mauchly1(y, A, S)
    assert np.isclose(r.z, x2)
    assert r.df[1] == df
    assert np.isclose(r.p, stats.chi2.sf(x2, df))


def test_two_conditions_are_refused():
    from spm1d.exceptions import SPM1DError
    y, A, S = spm1d.rng.ANOVA1RM(2, nsubj=10, seed=0).random().astuple()
    with pytest.raises(SPM1DError):
        spher.mauchly1(y, A, S)
