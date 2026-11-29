'''
The three-way repeated-measures design ANOVA3RM.
'''

import itertools

import numpy as np
import pytest

import spm1d
from spm1d.stats._glm.design.designs import ANOVA3RM
from spm1d._la import rank


EFFECTS = ['A', 'B', 'C', 'AB', 'AC', 'BC', 'ABC']


def rm_labels(a, b, c, ns):
    '''Every subject measured once at every A-by-B-by-C combination.'''
    A, B, C, S = [], [], [], []
    for s in range(ns):
        for i, j, k in itertools.product(range(a), range(b), range(c)):
            A.append(i); B.append(j); C.append(k); S.append(s)
    return [np.asarray(x) for x in (A, B, C, S)]


def _ss(y, *labels):
    '''Between-group sum of squares for the grouping the labels define.'''
    keys = list( zip(*[l.tolist()  for l in labels]) )
    keys = np.asarray( [sorted(set(keys)).index(k)  for k in keys] )
    gm   = y.mean()
    return sum( (y[keys==u].mean() - gm)**2 * (keys==u).sum()
                for u in np.unique(keys) )


TERMS = {'A': ('A',), 'B': ('B',), 'C': ('C',), 'AB': ('A', 'B'),
         'AC': ('A', 'C'), 'BC': ('B', 'C'), 'ABC': ('A', 'B', 'C')}


def classical_rm(y, A, B, C, S):
    '''F and (df, dfe) per effect from the separate-strata decomposition.'''
    lab     = dict(A=A, B=B, C=C)
    a, b, c = [np.unique(x).size  for x in (A, B, C)]
    ns      = np.unique(S).size
    n       = dict(A=a-1, B=b-1, C=c-1)
    n['AB']  = n['A'] * n['B']
    n['AC']  = n['A'] * n['C']
    n['BC']  = n['B'] * n['C']
    n['ABC'] = n['A'] * n['B'] * n['C']

    SS = {'A': _ss(y, A), 'B': _ss(y, B), 'C': _ss(y, C)}
    SS['AB']  = _ss(y, A, B) - SS['A'] - SS['B']
    SS['AC']  = _ss(y, A, C) - SS['A'] - SS['C']
    SS['BC']  = _ss(y, B, C) - SS['B'] - SS['C']
    SS['ABC'] = (_ss(y, A, B, C) - SS['A'] - SS['B'] - SS['C']
                 - SS['AB'] - SS['AC'] - SS['BC'])
    ssS = _ss(y, S)

    out, err = {}, {}
    for e in EFFECTS:
        facs = [lab[k]  for k in TERMS[e]]
        tot  = _ss(y, S, *facs) - ssS
        for sub in ('A', 'B', 'C', 'AB', 'AC', 'BC'):
            if (sub != e) and (set(sub) <= set(e)):
                tot = tot - SS[sub] - err[sub]
        tot    = tot - SS[e]
        err[e] = tot
        dfe    = (ns - 1) * n[e]
        out[e] = ((SS[e] / n[e]) / (tot / dfe), n[e], dfe)
    return out


def _data(A, B, C, S, seed):
    rng = np.random.default_rng(seed)
    s   = rng.normal(size=np.unique(S).size)
    return s[S] + rng.normal(size=A.size) + 0.6*C + 0.3*A*C + 0.4*B


def _assert_matches(ref, spms):
    for e, spm in zip(EFFECTS, spms):
        f, d0, d1 = ref[e]
        assert (float(spm.df[0]), float(spm.df[1])) == (d0, d1), e
        assert float( np.asarray(spm.z).ravel()[0] ) == pytest.approx(f, rel=1e-10), e


@pytest.mark.parametrize('a,b,c,ns', [(2, 2, 3, 5), (2, 2, 2, 4), (2, 3, 2, 4),
                                      (3, 2, 2, 3), (2, 3, 4, 3), (3, 3, 2, 3)])
def test_matches_the_separate_strata_decomposition(a, b, c, ns):
    A, B, C, S = rm_labels(a, b, c, ns)
    y = _data(A, B, C, S, seed=a*1000 + b*100 + c*10 + ns)
    _assert_matches( classical_rm(y, A, B, C, S),
                     list( spm1d.stats.anova3rm(y, A, B, C, S) ) )


@pytest.mark.parametrize('a,b,c,ns', [(2, 2, 3, 5), (2, 2, 2, 4), (2, 3, 2, 4),
                                      (3, 2, 2, 3), (2, 3, 4, 3), (3, 3, 2, 3)])
def test_agrees_with_v04_exactly(a, b, c, ns):
    v4 = pytest.importorskip('spm1d_v4')
    A, B, C, S = rm_labels(a, b, c, ns)
    y    = _data(A, B, C, S, seed=a*1000 + b*100 + c*10 + ns)
    want = v4.stats.anova3rm(y, A, B, C, S, equal_var=True)
    got  = list( spm1d.stats.anova3rm(y, A, B, C, S) )
    for e, s4, s5 in zip(EFFECTS, want, got):
        assert (float(s5.df[0]), float(s5.df[1])) == (float(s4.df[0]),
                                                      float(s4.df[1])), e
        assert float( np.asarray(s5.z).ravel()[0] ) == pytest.approx(
                float(np.asarray(s4.z).ravel()[0]), rel=1e-10), e


@pytest.mark.parametrize('a,b,c,ns', [(2, 2, 3, 5), (2, 3, 4, 3), (3, 3, 2, 3)])
def test_the_design_is_saturated(a, b, c, ns):
    A, B, C, S = rm_labels(a, b, c, ns)
    d = ANOVA3RM(A, B, C, S)
    assert rank(d.X) == d.J
    assert int(d.J - rank(d.X)) == 0


@pytest.mark.parametrize('a,b,c,ns', [(2, 2, 3, 5), (2, 3, 4, 3)])
def test_each_effect_has_its_own_stratum(a, b, c, ns):
    A, B, C, S = rm_labels(a, b, c, ns)
    y    = _data(A, B, C, S, seed=1)
    spms = list( spm1d.stats.anova3rm(y, A, B, C, S) )
    want = {'A': a-1, 'B': b-1, 'C': c-1, 'AB': (a-1)*(b-1), 'AC': (a-1)*(c-1),
            'BC': (b-1)*(c-1), 'ABC': (a-1)*(b-1)*(c-1)}
    for e, spm in zip(EFFECTS, spms):
        assert float(spm.df[1]) == (ns - 1) * want[e], e


def test_procedure_is_exported_and_returns_seven_named_effects():
    assert callable( getattr(spm1d.stats, 'anova3rm', None) )
    A, B, C, S = rm_labels(2, 2, 3, 4)
    y    = _data(A, B, C, S, seed=2)
    spms = list( spm1d.stats.anova3rm(y, A, B, C, S) )
    assert [spm.contrast.name for spm in spms] == [
        'Main A', 'Main B', 'Main C', 'Interaction A:B',
        'Interaction A:C', 'Interaction B:C', 'Interaction A:B:C' ]


def test_one_subject_raises():
    from spm1d.exceptions import SPM1DError
    A, B, C, S = rm_labels(2, 2, 2, 1)
    y = _data(A, B, C, S, seed=3)
    with pytest.raises(SPM1DError, match='[Oo]nly one subject'):
        spm1d.stats.anova3rm(y, A, B, C, S)


def test_the_design_refuses_a_covariance_model():
    from spm1d.exceptions import SPM1DError
    A, B, C, S = rm_labels(2, 2, 3, 6)
    d = ANOVA3RM(A, B, C, S)
    assert d.get_variance_model('iid') is None
    for cm in ('unstructured', 'anything else'):
        with pytest.raises(SPM1DError, match='iid'):
            d.get_variance_model(cm)


@pytest.mark.filterwarnings('ignore::spm1d.exceptions.SPM1DDeprecationWarning')
def test_the_procedure_takes_cov_model_and_accepts_only_iid():
    import inspect
    from spm1d.exceptions import SPM1DError
    par = inspect.signature(spm1d.stats.anova3rm).parameters
    assert 'cov_model' in par and 'equal_var' in par
    A, B, C, S = rm_labels(2, 2, 3, 6)
    np.random.seed(0)
    y = np.random.randn(A.size)
    z = [float(f[0].z)  for f in (spm1d.stats.anova3rm(y, A, B, C, S),
                                  spm1d.stats.anova3rm(y, A, B, C, S, cov_model='iid'),
                                  spm1d.stats.anova3rm(y, A, B, C, S, equal_var=True))]
    assert z[0] == pytest.approx(z[1]) == pytest.approx(z[2])
    for kw in (dict(cov_model='unstructured'), dict(equal_var=False)):
        with pytest.raises(SPM1DError, match='iid'):
            spm1d.stats.anova3rm(y, A, B, C, S, **kw)


def test_1d_runs_and_agrees_with_0d_at_a_node():
    rft1d = pytest.importorskip('rft1d')
    A, B, C, S = rm_labels(2, 2, 3, 5)
    np.random.seed(0)
    y   = rft1d.randn1d(A.size, 41, 10.0, pad=True)
    s1d = list( spm1d.stats.anova3rm(y, A, B, C, S) )
    s0d = list( spm1d.stats.anova3rm(y[:, 20], A, B, C, S) )
    for a1, a0 in zip(s1d, s0d):
        assert float(a1.z[20]) == pytest.approx(float(a0.z), rel=1e-10)
