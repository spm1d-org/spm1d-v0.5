'''
Sequential sums of squares.
'''

import itertools

import numpy as np
import pytest

import spm1d


def _rm3(a, b, c, ns):
    A, B, C, S = [], [], [], []
    for s in range(ns):
        for i, j, k in itertools.product(range(a), range(b), range(c)):
            A.append(i); B.append(j); C.append(k); S.append(s)
    return [np.asarray(x) for x in (A, B, C, S)]


def _rm2(a, b, ns):
    A, B, S = [], [], []
    for s in range(ns):
        for i, j in itertools.product(range(a), range(b)):
            A.append(i); B.append(j); S.append(s)
    return [np.asarray(x) for x in (A, B, S)]


def _onerm3(a, b, c, ns):
    '''A and B between subjects and C within.'''
    A, B, C, S, s = [], [], [], [], 0
    for i in range(a):
        for j in range(b):
            for _ in range(ns):
                for k in range(c):
                    A.append(i); B.append(j); C.append(k); S.append(s)
                s += 1
    return [np.asarray(x) for x in (A, B, C, S)]


def _z(spms):
    return [float( np.asarray(s.z).ravel()[0] )  for s in spms]


SHAPES3 = [(2, 2, 3, 5), (2, 2, 2, 4), (2, 3, 2, 4), (3, 2, 2, 3),
           (2, 3, 4, 3), (3, 3, 2, 3)]


@pytest.mark.parametrize('a,b,c,ns', SHAPES3)
def test_anova3rm_f_is_never_negative(a, b, c, ns):
    A, B, C, S = _rm3(a, b, c, ns)
    for seed in range(8):
        y = np.random.default_rng(seed).standard_normal( A.size )
        z = _z( spm1d.stats.anova3rm(y, A, B, C, S) )
        assert all( np.isfinite(v)  for v in z ), (a, b, c, ns, seed, z)
        assert min(z) >= 0, (a, b, c, ns, seed, z)


@pytest.mark.parametrize('a,b,ns', [(2, 3, 8), (3, 3, 6), (2, 2, 5), (3, 4, 6)])
def test_anova2rm_f_is_never_negative(a, b, ns):
    A, B, S = _rm2(a, b, ns)
    for seed in range(8):
        y = np.random.default_rng(seed).standard_normal( A.size )
        z = _z( spm1d.stats.anova2rm(y, A, B, S) )
        assert all( np.isfinite(v)  for v in z ), (a, b, ns, seed, z)
        assert min(z) >= 0, (a, b, ns, seed, z)


@pytest.mark.parametrize('a,b,c,ns', [(2, 2, 3, 3), (2, 3, 2, 4)])
def test_the_mixed_designs_use_the_same_path_and_are_also_clean(a, b, c, ns):
    A, B, C, S = _onerm3(a, b, c, ns)
    for seed in range(8):
        y = np.random.default_rng(seed).standard_normal( A.size )
        z = _z( spm1d.stats.anova3onerm(y, A, B, C, S) )
        assert all( np.isfinite(v)  for v in z ), (a, b, c, ns, seed, z)
        assert min(z) >= 0, (a, b, c, ns, seed, z)


def test_the_sum_of_squares_is_a_squared_norm(monkeypatch):
    from spm1d.stats._glm.fit import GLMFit
    from spm1d.stats._glm.design.designs import ANOVA3RM

    A, B, C, S = _rm3(2, 2, 3, 5)
    y = np.random.default_rng(0).standard_normal( A.size )
    d = ANOVA3RM(A, B, C, S)
    for tol in (1e-7, 1e-3, 1e-12):
        monkeypatch.setattr(GLMFit, '_RANK_TOL', tol)
        fit = d.get_model().fit( y )  if hasattr(d, 'get_model') else None
        if fit is None:
            from spm1d.stats._glm.models import GeneralLinearModel
            fit = GeneralLinearModel( d.X, d.df0, None ).fit( y )
        for c in d.contrasts:
            xcols = getattr(c, 'xcols', None)
            if xcols is None:
                continue
            ss = fit._ss_seq( *xcols )
            assert float( np.asarray(ss).ravel()[0] ) >= 0, (tol, c.name)
