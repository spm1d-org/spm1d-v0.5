'''
traceMV.
'''

import numpy as np
import pytest

from spm1d._la import traceMV, traceRV, _rank_at, orth
from spm1d.stats._glm.design import designs as D


def _anova1rm(k, n):
    A = np.array(sum([[i] * n for i in range(k)], []))
    S = np.array(list(range(n)) * k)
    return D.ANOVA1RM(A, S)


def _anova2rm(nsubj=8):
    a, b, s = [], [], []
    for i in range(nsubj):
        for ia in range(2):
            for ib in range(2):
                a.append(ia); b.append(ib); s.append(i)
    return D.ANOVA2RM(*map(np.array, (a, b, s)))


def _anova3rm(nsubj=6):
    a, b, c, s = [], [], [], []
    for i in range(nsubj):
        for ia in range(2):
            for ib in range(2):
                for ic in range(3):
                    a.append(ia); b.append(ib); c.append(ic); s.append(i)
    return D.ANOVA3RM(*map(np.array, (a, b, c, s)))


@pytest.mark.parametrize('name,ctor', [('anova2rm', _anova2rm),
                                       ('anova3rm', _anova3rm)])
def test_a_wide_design_does_not_raise(name, ctor):
    d = ctor()
    X = np.asarray(d.X, dtype=float)
    assert X.shape[1] > X.shape[0], 'this design is no longer wide; pick another'
    V = np.eye(X.shape[0])
    for c in d.get_contrast_matrices():
        trMV, trMVMV = traceMV(V, X, np.asarray(c, dtype=float))
        assert np.isfinite(trMV) and np.isfinite(trMVMV)


@pytest.mark.parametrize('name,ctor', [('anova2rm', _anova2rm),
                                       ('anova3rm', _anova3rm)])
def test_under_identity_trmv_is_the_contrast_rank(name, ctor):
    d = ctor()
    X = np.asarray(d.X, dtype=float)
    V = np.eye(X.shape[0])
    for c in d.get_contrast_matrices():
        c = np.asarray(c, dtype=float)
        trMV, _ = traceMV(V, X, c)
        assert trMV == pytest.approx( float(np.linalg.matrix_rank(c)) )


@pytest.mark.parametrize('k,n', [(3, 8), (4, 8), (2, 10)])
def test_identity_gives_the_contrast_rank_for_tall_designs_too(k, n):
    d = _anova1rm(k, n)
    X = np.asarray(d.X, dtype=float)
    V = np.eye(X.shape[0])
    for c in d.get_contrast_matrices():
        c = np.asarray(c, dtype=float)
        trMV, _ = traceMV(V, X, c)
        assert trMV == pytest.approx( float(np.linalg.matrix_rank(c)) )


def test_an_indefinite_v_still_returns_finite_traces():
    rng = np.random.default_rng(0)
    d   = _anova1rm(3, 8)
    X   = np.asarray(d.X, dtype=float)
    E   = rng.standard_normal((X.shape[0], X.shape[0]))
    V   = 0.5 * (E + E.T)
    for c in d.get_contrast_matrices():
        trMV, trMVMV = traceMV(V, X, np.asarray(c, dtype=float))
        assert np.isfinite(trMV) and np.isfinite(trMVMV)


@pytest.mark.parametrize('k,n', [(3, 8), (4, 8)])
def test_the_two_traces_agree_about_rank(k, n):
    X = np.asarray( _anova1rm(k, n).X, dtype=float )
    assert _rank_at(X) == orth(X).shape[1]


def test_rank_at_is_relative_and_survives_scaling():
    X = np.diag([3.0, 2.0, 1e-14])
    assert _rank_at(X) == 2
    assert _rank_at(1e6 * X) == 2
    assert _rank_at(1e-6 * X) == 2


def test_rank_at_handles_degenerate_input():
    assert _rank_at( np.zeros((4, 3)) ) == 0
    assert _rank_at( np.zeros((0, 3)) ) == 0
