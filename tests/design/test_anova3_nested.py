'''
The ANOVA3 and ANOVA2NESTED designs.
'''

import numpy as np
import pytest

import spm1d
from spm1d.exceptions import SPM1DError

v4 = pytest.importorskip('spm1d_v4')


def nested_labels(nA, nB, n):
    A, B, lab = [], [], 0
    for a in range(nA):
        for b in range(nB):
            A += [a] * n
            B += [lab] * n
            lab += 1
    return np.array(A), np.array(B)


def crossed_labels(nA, nB, nC, n):
    A, B, C = [], [], []
    for a in range(nA):
        for b in range(nB):
            for c in range(nC):
                A += [a] * n; B += [b] * n; C += [c] * n
    return np.array(A), np.array(B), np.array(C)


def _same(rv5, rv4):
    assert len(rv5) == len(rv4)
    for a, b in zip(rv5, rv4):
        assert np.allclose( np.asarray(a.z), np.asarray(b.z) ), (a.z, b.z)
        assert tuple(int(x) for x in a.df) == tuple(int(x) for x in b.df), (a.df, b.df)


@pytest.mark.parametrize('nA,nB,n', [(2,3,4), (3,2,5), (2,4,3), (4,3,4), (3,3,6)])
def test_anova2nested_matches_v04(nA, nB, n):
    A, B = nested_labels(nA, nB, n)
    y    = np.random.default_rng(nA * 100 + nB * 10 + n).normal(size=A.size)
    y[:n] += 1.0
    _same( spm1d.stats.anova2nested(y, A, B),
           v4.stats.anova2nested(y, A, B, equal_var=True) )


@pytest.mark.parametrize('nA,nB,nC,n', [(2,2,3,4), (3,2,2,4), (2,3,2,5)])
def test_anova3_matches_v04(nA, nB, nC, n):
    A, B, C = crossed_labels(nA, nB, nC, n)
    y       = np.random.default_rng(nA + nB + nC + n).normal(size=A.size)
    y[:n]  += 1.0
    _same( spm1d.stats.anova3(y, A, B, C, cov_model='iid'),
           v4.stats.anova3(y, A, B, C, equal_var=True) )


def test_anova2nested_uses_the_nested_error_term():
    A, B = nested_labels(2, 3, 4)
    y    = np.random.default_rng(0).normal(size=A.size)
    rA, rB = spm1d.stats.anova2nested(y, A, B)
    assert rA.df == (1, 4)      # 4 = B(A) df, NOT 18
    assert rB.df == (4, 18)     # B(A) against the residual


def test_1d_matches_v04():
    rft1d = pytest.importorskip('rft1d')
    A, B  = nested_labels(2, 3, 4)
    np.random.seed(0)
    y = rft1d.randn1d(A.size, 41, 10.0, pad=True)
    _same( spm1d.stats.anova2nested(y, A, B),
           v4.stats.anova2nested(y, A, B, equal_var=True) )


def test_nested_factor_is_parsed_as_nested():
    from spm1d.stats._glm.design.factors import Factor, FactorNested
    A, B = nested_labels(2, 3, 4)
    fA   = Factor(A, name='A')
    fB   = FactorNested(B, fA, name='B')
    assert len(fB.u) == 2                 # one array per level of A
    assert [len(u) for u in fB.u] == [3, 3]
    X = fB.get_design_main()
    assert X.shape == (A.size, 4)         # (nB-1) per level of A
    assert set(np.unique(X)) <= {0.0, 1.0}


def test_unbalanced_and_degenerate_nesting_are_refused():
    A = np.array([0]*8 + [1]*4)
    B = np.array([0]*4 + [1]*4 + [2]*4)      # 2 levels in A=0, 1 in A=1
    with pytest.raises(SPM1DError, match='two levels of B'):
        spm1d.stats.anova2nested(np.random.randn(12), A, B)
    A2 = np.array([0]*12 + [1]*8)
    B2 = np.array(sum([[b]*4 for b in range(5)], []))   # 3 in A=0, 2 in A=1
    with pytest.raises(SPM1DError, match='balanced'):
        spm1d.stats.anova2nested(np.random.randn(20), A2, B2)


def test_a_covariance_model_is_refused_for_a_nested_design():
    from spm1d.stats._glm.design.designs import ANOVA2NESTED
    from spm1d.stats._glm.ui import _glm_via_design
    A, B = nested_labels(2, 3, 4)
    y    = np.random.default_rng(1).normal(size=A.size)
    with pytest.raises(SPM1DError, match='cov_model="iid"'):
        _glm_via_design(y, ANOVA2NESTED(A, B), 'unstructured')


def test_permutation_uses_the_same_statistic():
    from spm1d.prob._perm.calculators import CalculatorANOVA2nested
    A, B = nested_labels(2, 3, 4)
    y    = np.random.default_rng(2).normal(size=A.size)
    obs  = [float(s.z)  for s in spm1d.stats.anova2nested(y, A, B)]
    calc = [float(x)    for x in CalculatorANOVA2nested(A, B).get_test_stat(y)]
    assert np.allclose( obs, calc )


@pytest.mark.parametrize('proc', ['anova2nested', 'anova3'])
def test_permutation_runs(proc):
    if proc == 'anova2nested':
        A, B = nested_labels(2, 3, 4)
        spm  = spm1d.stats.anova2nested(np.random.default_rng(3).normal(size=A.size), A, B)
    else:
        A, B, C = crossed_labels(2, 2, 3, 4)
        spm = spm1d.stats.anova3(np.random.default_rng(4).normal(size=A.size), A, B, C, cov_model='iid')
    r = spm.inference(0.05, method='perm', nperm=100)
    assert len(r) == (2 if proc == 'anova2nested' else 7)


def test_anova3_cell_variance_model_has_one_component_per_cell():
    from spm1d.stats._glm.design.designs import ANOVA3
    A, B, C = crossed_labels(2, 2, 3, 4)
    QQ = ANOVA3(A, B, C).get_variance_model('unstructured')
    assert len(QQ) == 2 * 2 * 3
    assert np.allclose( sum(QQ), np.eye(A.size) )   # they partition the identity


def nested3_labels(nA, nB, nC, n):
    A, B, C, bl, cl = [], [], [], 0, 0
    for a in range(nA):
        for b in range(nB):
            for c in range(nC):
                A += [a] * n; B += [bl] * n; C += [cl] * n; cl += 1
            bl += 1
    return np.array(A), np.array(B), np.array(C)


def onerm_labels(nA, nB, ns):
    A, B, S = [], [], []
    for a in range(nA):
        for s in range(ns):
            for b in range(nB):
                A.append(a); B.append(b); S.append(a * ns + s)
    return np.array(A), np.array(B), np.array(S)


@pytest.mark.parametrize('nA,nB,nC,n', [(2,2,2,3), (2,3,2,3), (3,2,2,4)])
def test_anova3nested_matches_v04(nA, nB, nC, n):
    A, B, C = nested3_labels(nA, nB, nC, n)
    y = np.random.default_rng(nA*7 + nB*5 + nC*3 + n).normal(size=A.size)
    y[:n] += 1.0
    _same( spm1d.stats.anova3nested(y, A, B, C),
           v4.stats.anova3nested(y, A, B, C, equal_var=True) )


@pytest.mark.parametrize('nA,nB,ns', [(2,3,4), (3,2,5), (2,4,3)])
def test_anova2onerm_matches_v04(nA, nB, ns):
    A, B, S = onerm_labels(nA, nB, ns)
    y = np.random.default_rng(nA*11 + nB*5 + ns).normal(size=A.size)
    y[:nB] += 1.0
    _same( spm1d.stats.anova2onerm(y, A, B, S),
           v4.stats.anova2onerm(y, A, B, S, equal_var=True) )


def test_anova2onerm_error_terms_are_not_the_residual():
    A, B, S = onerm_labels(2, 3, 4)
    y = np.random.default_rng(0).normal(size=A.size)
    rA, rB, rAB = spm1d.stats.anova2onerm(y, A, B, S)
    assert rA.df  == (1, 6)
    assert rB.df  == (2, 12)
    assert rAB.df == (2, 12)


def test_a_saturated_design_is_not_refused():
    from spm1d.stats._glm.design.designs import ANOVA2ONERM
    from spm1d._la import rank
    A, B, S = onerm_labels(2, 3, 4)
    d = ANOVA2ONERM(A, B, S)
    assert rank(d.X) == d.J                     # saturated
    assert not d._uses_residual()
    d.validate( np.random.randn(A.size) )       # must not raise


def test_1d_matches_v04_for_both():
    rft1d = pytest.importorskip('rft1d')
    A3, B3, C3 = nested3_labels(2, 2, 2, 3)
    np.random.seed(0)
    y3 = rft1d.randn1d(A3.size, 41, 10.0, pad=True)
    _same( spm1d.stats.anova3nested(y3, A3, B3, C3),
           v4.stats.anova3nested(y3, A3, B3, C3, equal_var=True) )
    Ao, Bo, So = onerm_labels(2, 3, 4)
    np.random.seed(1)
    yo = rft1d.randn1d(Ao.size, 41, 10.0, pad=True)
    with pytest.warns(UserWarning, match='Only one observation per subject'):
        spm4 = v4.stats.anova2onerm(yo, Ao, Bo, So, equal_var=True)
    _same( spm1d.stats.anova2onerm(yo, Ao, Bo, So), spm4 )


@pytest.mark.parametrize('proc', ['anova3nested', 'anova2onerm'])
def test_permutation_runs_and_matches_the_observed_statistic(proc):
    from spm1d.prob._perm import calculators
    if proc == 'anova3nested':
        A, B, C = nested3_labels(2, 2, 2, 3)
        args, calc = (A, B, C), calculators.CalculatorANOVA3nested
        spm = spm1d.stats.anova3nested(np.random.default_rng(5).normal(size=A.size), A, B, C)
        y   = spm.fit.y.ravel()
    else:
        A, B, S = onerm_labels(2, 3, 4)
        args, calc = (A, B, S), calculators.CalculatorANOVA2onerm
        spm = spm1d.stats.anova2onerm(np.random.default_rng(6).normal(size=A.size), A, B, S)
        y   = spm.fit.y.ravel()
    obs = [float(s.z)  for s in spm]
    got = [float(x)    for x in calc(*args).get_test_stat(y)]
    assert np.allclose( obs, got )
    r = spm.inference(0.05, method='perm', nperm=100)
    assert len(r) == len(obs)


def test_unbalanced_mixed_design_is_refused():
    A = np.array([0]*9 + [1]*6)
    B = np.array([0,1,2]*5)
    S = np.array(sum([[s]*3 for s in range(5)], []))    # 3 subjects in A=0, 2 in A=1
    with pytest.raises(SPM1DError, match='balanced'):
        spm1d.stats.anova2onerm(np.random.randn(15), A, B, S)


