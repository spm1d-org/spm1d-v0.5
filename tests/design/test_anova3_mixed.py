'''
The three-way mixed designs ANOVA3ONERM and ANOVA3TWORM.
'''

import itertools

import numpy as np
import pytest

import spm1d
from spm1d.stats._glm.design.designs import ANOVA3ONERM, ANOVA3TWORM
from spm1d.stats._glm.ui import _glm_via_design


EFFECTS = ['A', 'B', 'C', 'AB', 'AC', 'BC', 'ABC']


def onerm_labels(nA, nB, nC, ns):
    '''Factor labels for ANOVA3ONERM.'''
    A, B, C, S, s = [], [], [], [], 0
    for a in range(nA):
        for b in range(nB):
            for _ in range(ns):
                for c in range(nC):
                    A.append(a); B.append(b); C.append(c); S.append(s)
                s += 1
    return [np.asarray(x) for x in (A, B, C, S)]


def tworm_labels(nA, nB, nC, ns):
    '''Factor labels for ANOVA3TWORM.'''
    A, B, C, S, s = [], [], [], [], 0
    for a in range(nA):
        for _ in range(ns):
            for b in range(nB):
                for c in range(nC):
                    A.append(a); B.append(b); C.append(c); S.append(s)
            s += 1
    return [np.asarray(x) for x in (A, B, C, S)]


def _ss(y, g, *fac):
    '''Sum of squares between the cells defined by the given factor arrays.'''
    keys = list( zip(*fac) )
    out  = 0.0
    for u in set(keys):
        ind  = [k == u  for k in keys]
        out += sum(ind) * (y[ind].mean() - g) ** 2
    return out


def _fdf(SS, num, den):
    return { e: (SS[e] / num[e] / den[e][0], float(num[e]), float(den[e][1]))
             for e in EFFECTS }


def classical_onerm(y, A, B, C, S):
    '''Classical F values for ANOVA3ONERM.'''
    a, b, c = [np.unique(x).size  for x in (A, B, C)]
    n       = np.unique(S).size // (a * b)
    g       = y.mean()
    ssA, ssB, ssC = _ss(y, g, A), _ss(y, g, B), _ss(y, g, C)
    ssAB    = _ss(y, g, A, B) - ssA - ssB
    ssAC    = _ss(y, g, A, C) - ssA - ssC
    ssBC    = _ss(y, g, B, C) - ssB - ssC
    ssABC   = _ss(y, g, A, B, C) - ssA - ssB - ssC - ssAB - ssAC - ssBC
    ssBS    = _ss(y, g, S)                                # between-subjects
    ssSab   = ssBS - ssA - ssB - ssAB                     # S(AB)
    ssSabC  = ((y - g) ** 2).sum() - ssBS - ssC - ssAC - ssBC - ssABC
    dbs     = a * b * (n - 1)
    dws     = dbs * (c - 1)
    bs, ws  = (ssSab / dbs, dbs), (ssSabC / dws, dws)
    num = dict(A=a-1, B=b-1, C=c-1, AB=(a-1)*(b-1),
               AC=(a-1)*(c-1), BC=(b-1)*(c-1), ABC=(a-1)*(b-1)*(c-1))
    SS  = dict(A=ssA, B=ssB, C=ssC, AB=ssAB, AC=ssAC, BC=ssBC, ABC=ssABC)
    den = dict(A=bs, B=bs, AB=bs, C=ws, AC=ws, BC=ws, ABC=ws)
    return _fdf(SS, num, den)


def classical_tworm(y, A, B, C, S):
    '''Classical F values for ANOVA3TWORM.'''
    a, b, c = [np.unique(x).size  for x in (A, B, C)]
    n       = np.unique(S).size // a
    g       = y.mean()
    ssS, ssB, ssC = _ss(y, g, S), _ss(y, g, B), _ss(y, g, C)
    ssSB    = _ss(y, g, S, B) - ssS - ssB
    ssSC    = _ss(y, g, S, C) - ssS - ssC
    ssBC    = _ss(y, g, B, C) - ssB - ssC
    ssSBC   = ((y - g) ** 2).sum() - ssS - ssB - ssC - ssSB - ssSC - ssBC
    ssA     = _ss(y, g, A)
    ssAB    = _ss(y, g, A, B) - ssA - ssB
    ssAC    = _ss(y, g, A, C) - ssA - ssC
    ssABC   = _ss(y, g, A, B, C) - ssA - ssB - ssC - ssAB - ssAC - ssBC
    dSa     = a * (n - 1)
    st      = { 'S':   ((ssS   - ssA)   / dSa, dSa),
                'SB':  ((ssSB  - ssAB)  / (dSa * (b - 1)), dSa * (b - 1)),
                'SC':  ((ssSC  - ssAC)  / (dSa * (c - 1)), dSa * (c - 1)),
                'SBC': ((ssSBC - ssABC) / (dSa * (b - 1) * (c - 1)),
                        dSa * (b - 1) * (c - 1)) }
    num = dict(A=a-1, B=b-1, C=c-1, AB=(a-1)*(b-1),
               AC=(a-1)*(c-1), BC=(b-1)*(c-1), ABC=(a-1)*(b-1)*(c-1))
    SS  = dict(A=ssA, B=ssB, C=ssC, AB=ssAB, AC=ssAC, BC=ssBC, ABC=ssABC)
    den = dict(A=st['S'], B=st['SB'], AB=st['SB'], C=st['SC'], AC=st['SC'],
               BC=st['SBC'], ABC=st['SBC'])
    return _fdf(SS, num, den)


def _assert_matches(ref, spms):
    for e, spm in zip(EFFECTS, spms):
        f, d0, d1 = ref[e]
        assert (float(spm.df[0]), float(spm.df[1])) == (d0, d1), e
        assert float( np.asarray(spm.z).ravel()[0] ) == pytest.approx(f, rel=1e-10), e


def _fit(cls, A, B, C, S, y):
    return list( _glm_via_design(y, cls(A, B, C, S), 'iid', None) )


def _data(A, B, C, S, seed):
    rng = np.random.default_rng(seed)
    s   = rng.normal(size=np.unique(S).size)
    return s[S] + rng.normal(size=A.size) + 0.6 * C + 0.3 * A * C + 0.4 * B


@pytest.mark.parametrize('nB,nC', [(2, 2), (2, 3), (3, 2), (2, 4), (4, 2), (3, 3)])
def test_the_subject_by_C_stratum_has_its_full_width(nB, nC):
    from spm1d.stats._glm.design.factors import Factor, FactorNestedTwoWay
    from spm1d._la import rank
    nA, ns = 2, 3
    A, B, C, S = onerm_labels(nA, nB, nC, ns)
    fA, fB, fC = Factor(A), Factor(B), Factor(C)
    fS = FactorNestedTwoWay(S, fA, fB)
    assert fS.get_design_main().shape[1] == nA * nB * (ns - 1)
    assert fS.get_design_interaction(fC).shape[1] == nA * nB * (nC - 1) * (ns - 1)
    X = ANOVA3ONERM(A, B, C, S).X
    assert rank(X) == A.size


@pytest.mark.parametrize('nA,nB,nC,ns', [(2, 2, 3, 3), (3, 2, 3, 5), (2, 3, 2, 3),
                                         (2, 3, 3, 3), (4, 3, 3, 2), (2, 2, 4, 3),
                                         (3, 4, 2, 2), (2, 2, 2, 5)])
def test_anova3onerm_matches_the_textbook_decomposition(nA, nB, nC, ns):
    A, B, C, S = onerm_labels(nA, nB, nC, ns)
    y = _data(A, B, C, S, seed=nA * 1000 + nB * 100 + nC * 10 + ns)
    _assert_matches( classical_onerm(y, A, B, C, S),
                     _fit(ANOVA3ONERM, A, B, C, S, y) )


@pytest.mark.parametrize('nA,nB,nC,ns', [(2, 2, 3, 3), (3, 2, 3, 5), (2, 3, 2, 3),
                                         (3, 3, 2, 4), (2, 3, 4, 3), (2, 2, 2, 2)])
def test_anova3tworm_matches_the_textbook_decomposition(nA, nB, nC, ns):
    A, B, C, S = tworm_labels(nA, nB, nC, ns)
    y = _data(A, B, C, S, seed=nA * 1000 + nB * 100 + nC * 10 + ns)
    _assert_matches( classical_tworm(y, A, B, C, S),
                     _fit(ANOVA3TWORM, A, B, C, S, y) )


def _v4_datasets():
    v4 = pytest.importorskip('spm1d_v4')
    return [('onerm', v4.data.uv0d.anova3onerm.NYUCaffeine(), ANOVA3ONERM, classical_onerm),
            ('onerm', v4.data.uv0d.anova3onerm.Southampton3onerm(), ANOVA3ONERM, classical_onerm),
            ('tworm', v4.data.uv0d.anova3tworm.NYUHiringExperience(), ANOVA3TWORM, classical_tworm),
            ('tworm', v4.data.uv0d.anova3tworm.Southampton3tworm(), ANOVA3TWORM, classical_tworm)]


@pytest.mark.parametrize('ind', range(4))
def test_matches_the_published_example_results(ind):
    which, dataset, cls, ref = _v4_datasets()[ind]
    y, A, B, C, S = dataset.get_data()
    spms = _fit(cls, A, B, C, S, np.asarray(y, dtype=float))
    for spm, z, df in zip(spms, dataset.z, dataset.df):
        assert (float(spm.df[0]), float(spm.df[1])) == (float(df[0]), float(df[1]))
        assert float( np.asarray(spm.z).ravel()[0] ) == pytest.approx(z, abs=dataset._atol)
    _assert_matches( ref(np.asarray(y, dtype=float), A, B, C, S), spms )


@pytest.mark.parametrize('nB,nC', [(2, 2), (2, 3), (3, 2), (2, 4), (4, 2)])
def test_v04_builds_the_subject_by_C_stratum_at_full_width(nB, nC):
    from spm1d._la import rank
    v4f = pytest.importorskip('spm1d_v4.stats.anova.factors')
    nA, ns     = 2, 3
    A, B, C, S = onerm_labels(nA, nB, nC, ns)
    fA, fB, fC = v4f.Factor(A), v4f.Factor(B), v4f.Factor(C)
    fS         = v4f.FactorNestedTwoWay(S, fA, fB)
    assert fS.get_design_main().shape[1] == nA * nB * (ns - 1)
    assert fS.get_design_interaction(fC).shape[1] == nA * nB * (nC-1) * (ns-1)
    blocks = [fA.get_design_main(), fB.get_design_main(), fC.get_design_main(),
              fS.get_design_main(), fA.get_design_interaction(fB),
              fA.get_design_interaction(fC), fB.get_design_interaction(fC),
              fC.get_design_interaction_3way(fA, fB),
              fS.get_design_interaction(fC), np.ones((A.size, 1))]
    assert rank( np.hstack(blocks) ) == A.size


@pytest.mark.parametrize('nA,nB,nC,ns', [(2,2,3,3), (2,3,2,3), (2,2,2,3),
                                         (2,3,4,3)])
def test_v04_anova3onerm_matches_the_textbook_decomposition(nA, nB, nC, ns):
    v4 = pytest.importorskip('spm1d_v4')
    A, B, C, S = onerm_labels(nA, nB, nC, ns)
    y = _data(A, B, C, S, seed=7)
    _assert_matches( classical_onerm(y, A, B, C, S),
                     v4.stats.anova3onerm(y, A, B, C, S, equal_var=True) )


@pytest.mark.parametrize('nA,nB,nC,ns', [(2,2,3,3), (2,3,2,3), (2,3,4,3)])
def test_anova3onerm_agrees_with_v04(nA, nB, nC, ns):
    v4 = pytest.importorskip('spm1d_v4')
    A, B, C, S = onerm_labels(nA, nB, nC, ns)
    y    = _data(A, B, C, S, seed=8)
    got  = _fit(ANOVA3ONERM, A, B, C, S, y)
    want = v4.stats.anova3onerm(y, A, B, C, S, equal_var=True)
    for e, s4, s5 in zip(EFFECTS, want, got):
        assert (float(s5.df[0]), float(s5.df[1])) == (float(s4.df[0]),
                                                      float(s4.df[1])), e
        assert float( np.asarray(s5.z).ravel()[0] ) == pytest.approx(
                float(s4.z), rel=1e-10), e


def test_three_way_mixed_procedures_are_exported():
    for name in ('anova3onerm', 'anova3tworm'):
        assert hasattr(spm1d.stats, name), name
        assert callable( getattr(spm1d.stats, name) ), name


@pytest.mark.parametrize('nA,nB,nC,ns', [(2, 2, 3, 3), (2, 3, 2, 3), (3, 2, 4, 3)])
def test_anova3onerm_procedure_matches_the_textbook_decomposition(nA, nB, nC, ns):
    A, B, C, S = onerm_labels(nA, nB, nC, ns)
    y = _data(A, B, C, S, seed=nA * 1000 + nB * 100 + nC * 10 + ns)
    _assert_matches( classical_onerm(y, A, B, C, S),
                     list( spm1d.stats.anova3onerm(y, A, B, C, S) ) )


@pytest.mark.parametrize('nA,nB,nC,ns', [(2, 2, 3, 3), (2, 3, 2, 3), (3, 2, 4, 3)])
def test_anova3tworm_procedure_matches_the_textbook_decomposition(nA, nB, nC, ns):
    A, B, C, S = tworm_labels(nA, nB, nC, ns)
    y = _data(A, B, C, S, seed=nA * 1000 + nB * 100 + nC * 10 + ns)
    _assert_matches( classical_tworm(y, A, B, C, S),
                     list( spm1d.stats.anova3tworm(y, A, B, C, S) ) )


@pytest.mark.parametrize('name', ['anova3onerm', 'anova3tworm'])
def test_three_way_mixed_procedures_return_seven_effects(name):
    A, B, C, S = (onerm_labels if name=='anova3onerm' else tworm_labels)(2, 2, 3, 3)
    y    = _data(A, B, C, S, seed=1)
    spms = list( getattr(spm1d.stats, name)(y, A, B, C, S) )
    assert len(spms) == 7
    assert [spm.contrast.name for spm in spms] == [
        'Main A', 'Main B', 'Main C', 'Interaction A:B',
        'Interaction A:C', 'Interaction B:C', 'Interaction A:B:C' ]
