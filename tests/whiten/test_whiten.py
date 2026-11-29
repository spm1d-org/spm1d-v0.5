'''
Whitening.
'''

import numpy as np
import pytest

from spm1d.stats._glm.whiten import inv_sqrtm, psd_eigh, whiten_fit


def _pd(n=6, seed=0):
    rng = np.random.default_rng(seed)
    A   = rng.normal(size=(n, n))
    return A @ A.T


def _indefinite(n=6, seed=0, nneg=2):
    V    = _pd(n, seed)
    w, U = np.linalg.eigh(V)
    w[:nneg] = -np.abs(w[:nneg])
    return (U * w) @ U.T


def test_w_squared_is_the_inverse_when_v_is_positive_definite():
    V = _pd()
    W = inv_sqrtm(V)
    assert np.allclose(W, W.T)                          # symmetric by construction
    assert np.allclose(W @ W.T, np.linalg.inv(V))
    assert np.allclose(W @ V @ W.T, np.eye(V.shape[0]))  # exact whitening


def test_positive_definite_v_is_untouched_by_every_policy():
    V = _pd()
    for psd in ('clip', 'ridge', 'abs', 'none'):
        _, d = inv_sqrtm(V, psd=psd, return_diagnostics=True)
        assert d.n_negative == 0
        assert d.relerr < 1e-12
        assert d.rank_used == V.shape[0]


def test_none_refuses_an_indefinite_v_and_says_why():
    with pytest.raises(ValueError) as e:
        inv_sqrtm(_indefinite(), psd='none')
    msg = str(e.value).lower()
    assert 'positive definite' in msg
    assert 'repeated-measures' in msg       # names the case this arises in


def test_clip_is_the_minimum_frobenius_change():
    V = _indefinite()
    _, dclip = inv_sqrtm(V, psd='clip', return_diagnostics=True)
    for psd in ('ridge', 'abs'):
        _, d = inv_sqrtm(V, psd=psd, return_diagnostics=True)
        assert dclip.relerr <= d.relerr + 1e-12


def test_clip_drops_rank_and_abs_does_not():
    V = _indefinite(nneg=2)
    _, dc = inv_sqrtm(V, psd='clip', return_diagnostics=True)
    _, da = inv_sqrtm(V, psd='abs',  return_diagnostics=True)
    assert dc.rank_used == V.shape[0] - 2
    assert da.rank_used == V.shape[0]


def test_unknown_policy_raises():
    with pytest.raises(ValueError, match='unknown psd policy'):
        psd_eigh(_pd(), psd='nonsense')


def test_spm_thresholding_is_off_by_default_and_perturbs_when_on():
    V  = _pd()
    W0 = inv_sqrtm(V, threshold=False)
    W1 = inv_sqrtm(V, threshold=True)
    assert np.allclose(W0 @ V @ W0.T, np.eye(V.shape[0]))
    assert np.all( (W1 == 0) | (np.abs(W1) > 1e-6) )


def test_whiten_fit_residuals_are_orthogonal_to_the_whitened_design():
    V   = _pd(n=12, seed=1)
    rng = np.random.default_rng(2)
    X   = np.hstack([np.ones((12, 1)), rng.normal(size=(12, 2))])
    y   = rng.normal(size=(12, 5))
    wf  = whiten_fit(y, X, V)
    assert np.allclose(wf['Xw'].T @ wf['e'], 0, atol=1e-10)
    assert np.allclose(wf['Vw'], np.eye(12))          # exact whitening


def test_the_default_route_is_unchanged_by_the_new_keyword():
    import spm1d
    from spm1d.stats._glm.design.designs import ANOVA1RM
    from spm1d.stats._glm.ui import _glm_via_design
    rng  = np.random.default_rng(0)
    J, k = 10, 3
    y    = rng.normal(size=J * k)
    A    = np.array( sum([[i] * J  for i in range(k)], []) )
    S    = np.array( list(range(J)) * k )
    a    = spm1d.stats.anova1rm(y, A, S, cov_model='unstructured')
    b    = _glm_via_design(y, ANOVA1RM(A, S), 'unstructured', _whiten=False)
    assert np.isclose( float(a.z), float(b.z) )
    assert np.allclose( np.asarray(a.df, dtype=float),
                        np.asarray(b.df, dtype=float) )


def test_whitening_changes_the_answer_on_a_repeated_measures_design():
    from spm1d.stats._glm.design.designs import ANOVA1RM
    from spm1d.stats._glm.ui import _glm_via_design
    rng  = np.random.default_rng(0)
    J, k = 10, 3
    y    = rng.normal(size=J * k)
    A    = np.array( sum([[i] * J  for i in range(k)], []) )
    S    = np.array( list(range(J)) * k )
    a = _glm_via_design(y, ANOVA1RM(A, S), 'unstructured', _whiten=False)
    b = _glm_via_design(y, ANOVA1RM(A, S), 'unstructured', _whiten='clip')
    assert not np.isclose( float(a.z), float(b.z) )
    assert b.fit._whiten_diagnostics.n_negative > 0
