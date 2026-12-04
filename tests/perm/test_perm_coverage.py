'''
Procedures that support permutation inference.
'''

import itertools

import numpy as np
import pytest

import spm1d
from spm1d.exceptions import SPM1DUserWarning
from spm1d.exceptions import SPM1DError

rft1d = pytest.importorskip('rft1d')

J, K  = 8, 3
NPERM = 100


def _labels():
    A  = np.array( sum([[i] * J  for i in range(K)], []) )
    S  = np.array( list(range(J)) * K )
    return A, S


def _y0d(seed=0):
    return np.random.default_rng(seed).normal(size=J * K)


def _y1d(seed=0, Q=41, fwhm=10.0):
    np.random.seed(seed)
    return rft1d.randn1d(J * K, Q, fwhm, pad=True)


def _labels_nested2():
    return np.array([0]*12 + [1]*12), np.repeat(np.arange(4), 6)

def _labels_onerm2():
    A, B, S = [], [], []
    for a in range(2):
        for s in range(4):
            for b in range(3):
                A.append(a); B.append(b); S.append(a*4 + s)
    return [np.asarray(x) for x in (A, B, S)]

def _labels_3way():
    A = np.repeat([0, 1], 12)
    B = np.tile( np.repeat([0, 1], 6), 2 )
    C = np.tile( np.arange(3), 8 )
    return A, B, C

def _labels_nested3():
    A, B, C, bl, cl = [], [], [], 0, 0
    for a in range(2):
        for b in range(2):
            for c in range(2):
                A += [a]*3; B += [bl]*3; C += [cl]*3; cl += 1
            bl += 1
    return [np.asarray(x) for x in (A, B, C)]

def _labels_3onerm():
    A, B, C, S, s = [], [], [], [], 0
    for a in range(2):
        for b in range(2):
            for _ in range(3):
                for c in range(2):
                    A.append(a); B.append(b); C.append(c); S.append(s)
                s += 1
    return [np.asarray(x) for x in (A, B, C, S)]

def _labels_3tworm():
    A, B, C, S, s = [], [], [], [], 0
    for a in range(2):
        for _ in range(3):
            for b, c in itertools.product(range(2), range(2)):
                A.append(a); B.append(b); C.append(c); S.append(s)
            s += 1
    return [np.asarray(x) for x in (A, B, C, S)]

def _labels_3rm():
    A, B, C, S = [], [], [], []
    for s in range(3):
        for a, b, c in itertools.product(range(2), range(2), range(2)):
            A.append(a); B.append(b); C.append(c); S.append(s)
    return [np.asarray(x) for x in (A, B, C, S)]


def _cases(y):
    A, S = _labels()
    B    = np.array( ([0] * 4 + [1] * 4) * K )
    A2   = np.array( [0] * 12 + [1] * 12 )
    B2   = np.array( ([0] * 6 + [1] * 6) * 2 )
    S2   = np.array( list(range(6)) * 4 )
    An, Bn                 = _labels_nested2()
    Ao, Bo, So             = _labels_onerm2()
    A3, B3, C3             = _labels_3way()
    A3n, B3n, C3n          = _labels_nested3()
    Aon, Bon, Con, Son     = _labels_3onerm()
    Atw, Btw, Ctw, Stw     = _labels_3tworm()
    Arm, Brm, Crm, Srm     = _labels_3rm()
    return [
        ('ttest',        lambda: spm1d.stats.ttest(y)),
        ('ttest2',       lambda: spm1d.stats.ttest2(y[:12], y[12:], cov_model='iid')),
        ('regress',      lambda: spm1d.stats.regress(y, np.arange(J * K, dtype=float))),
        ('anova1',       lambda: spm1d.stats.anova1(y, A, cov_model='iid')),
        ('anova1rm',     lambda: spm1d.stats.anova1rm(y, A, S, cov_model='iid')),
        ('anova2',       lambda: spm1d.stats.anova2(y, A, B, cov_model='iid')),
        ('anova2rm',     lambda: spm1d.stats.anova2rm(y, A2, B2, S2, cov_model='iid')),
        ('anova2nested', lambda: spm1d.stats.anova2nested(y, An, Bn)),
        ('anova2onerm',  lambda: spm1d.stats.anova2onerm(y, Ao, Bo, So)),
        ('anova3',       lambda: spm1d.stats.anova3(y, A3, B3, C3, cov_model='iid')),
        ('anova3nested', lambda: spm1d.stats.anova3nested(y, A3n, B3n, C3n)),
        ('anova3onerm',  lambda: spm1d.stats.anova3onerm(y, Aon, Bon, Con, Son)),
        ('anova3tworm',  lambda: spm1d.stats.anova3tworm(y, Atw, Btw, Ctw, Stw)),
        ('anova3rm',     lambda: spm1d.stats.anova3rm(y, Arm, Brm, Crm, Srm)),
    ]


ALL = ['ttest', 'ttest2', 'regress', 'anova1', 'anova1rm', 'anova2', 'anova2rm',
       'anova2nested', 'anova2onerm', 'anova3', 'anova3nested', 'anova3onerm',
       'anova3tworm', 'anova3rm']


@pytest.mark.parametrize('name', ALL)
def test_perm_runs_0d(name):
    y = _y0d(1)
    fn = dict(_cases(y))[name]
    r  = fn().inference(0.05, method='perm', nperm=NPERM)
    for res in (r if isinstance(r, list) else [r]):
        assert np.isfinite( float(np.ravel(res.zc)[0]) )
        assert isinstance( res.h0reject, bool )


@pytest.mark.parametrize('name', ALL)
def test_perm_runs_1d(name):
    y = _y1d(1)
    fn = dict(_cases(y))[name]
    r  = fn().inference(0.05, method='perm', nperm=NPERM)
    for res in (r if isinstance(r, list) else [r]):
        assert np.isfinite( float(np.ravel(res.zc)[0]) )


@pytest.mark.parametrize('name,calc,args', [
    ('anova2nested', 'CalculatorANOVA2nested', _labels_nested2),
    ('anova2onerm',  'CalculatorANOVA2onerm',  _labels_onerm2),
    ('anova3',       'CalculatorANOVA3',       _labels_3way),
    ('anova3nested', 'CalculatorANOVA3nested', _labels_nested3),
    ('anova3onerm',  'CalculatorANOVA3onerm',  _labels_3onerm),
    ('anova3tworm',  'CalculatorANOVA3tworm',  _labels_3tworm),
    ('anova3rm',     'CalculatorANOVA3rm',     _labels_3rm),
])
def test_the_calculator_reproduces_the_observed_statistic_multi(name, calc, args):
    from spm1d.prob._perm import calculators
    y   = _y0d(5)
    obs = [float(np.asarray(spm.z).ravel()[0])  for spm in dict(_cases(y))[name]()]
    got = [float(np.asarray(z).ravel()[0])
           for z in getattr(calculators, calc)( *args() ).get_test_stat(y)]
    assert obs == pytest.approx(got, rel=1e-12), name


def test_the_anova_calculator_reproduces_the_observed_statistic():
    from spm1d.prob._perm.calculators import CalculatorANOVA1, CalculatorANOVA1rm
    y, (A, S) = _y0d(2), _labels()
    assert np.isclose( float(spm1d.stats.anova1(y, A, cov_model='iid').z),
                       CalculatorANOVA1(A).get_test_stat(y) )
    assert np.isclose( float(spm1d.stats.anova1rm(y, A, S, cov_model='iid').z),
                       CalculatorANOVA1rm(A, S).get_test_stat(y) )


def test_a_corrected_statistic_refuses_permutation():
    y, (A, S) = _y0d(3), _labels()
    for fn in (lambda: spm1d.stats.anova1rm(y, A, S, cov_model='unstructured'),):
        with pytest.raises(SPM1DError) as e:
            fn().inference(0.05, method='perm', nperm=NPERM)
        msg = str(e.value).lower()
        assert 'uncorrected' in msg
        assert 'cov_model="iid"' in msg
        assert 'needs no sphericity assumption' not in msg


def test_a_studentized_statistic_is_permuted():
    from spm1d.prob._perm import build_permuter
    from spm1d.prob._perm.permuters import get_permuter
    from spm1d._results._base import perm_args, check_perm_applicable
    from spm1d.prob._perm.calculators import CalculatorTtest2Studentized, CalculatorANOVA1Studentized
    y, (A, S) = _y0d(3), _labels()
    n  = y.size
    Au = np.repeat( [0, 1, 2], [n // 5, n // 3, n - n // 5 - n // 3] )
    y  = y * np.where( Au == 0, 3.0, 1.0 )        # unequal variances
    for fn, cls in ((lambda: spm1d.stats.ttest2(y[:7], y[7:]), CalculatorTtest2Studentized),
                    (lambda: spm1d.stats.anova1(y, Au), CalculatorANOVA1Studentized)):
        spm = fn()
        QQ  = check_perm_applicable( spm )
        assert QQ is not None
        p   = build_permuter( get_permuter(spm._testname, 0), perm_args(spm), 0, None, QQ )
        assert isinstance( p.calc, cls )
        assert np.isclose( p.get_test_stat_original(), float(spm.z), rtol=1e-10 )
        p0  = build_permuter( get_permuter(spm._testname, 0), perm_args(spm), 0, None, None )
        assert not np.isclose( p0.get_test_stat_original(), float(spm.z), rtol=1e-3 )
        spmi = spm.inference( 0.05, method='perm', nperm=NPERM )
        assert np.isfinite( float(spmi.zc) )
    yA, yB = y[:7], y[7:]
    spm    = spm1d.stats.ttest2( yA, yB )
    p      = build_permuter( get_permuter('ttest2', 0), perm_args(spm), 0, None, check_perm_applicable(spm) )
    yy     = np.hstack( [yA, yB] )
    rng    = np.random.default_rng( 0 )
    for _ in range(20):
        ones   = rng.permutation( yy.size )[:yA.size]
        labels = np.zeros( yy.size, dtype=int )
        labels[ones] = 1
        a, b   = yy[labels==0], yy[labels==1]
        welch  = (a.mean() - b.mean()) / np.sqrt( a.var(ddof=1)/a.size + b.var(ddof=1)/b.size )
        assert np.isclose( p.get_test_stat_ones( ones ), welch, rtol=1e-10 )


def test_keyword_calls_reach_the_permuter():
    y, (A, S) = _y0d(4), _labels()
    a = spm1d.stats.anova1rm(y, A, S, cov_model='iid').inference(0.05, method='perm', nperm=NPERM)
    np.random.seed(0)
    b = spm1d.stats.anova1rm(y=y, A=A, SUBJ=S, cov_model='iid').inference(0.05, method='perm', nperm=NPERM)
    assert np.isfinite( float(b.zc) )


def test_multi_effect_results_are_real_inference_objects():
    y = _y0d(5)
    A = np.array( sum([[i] * J  for i in range(K)], []) )
    B = np.array( ([0] * 4 + [1] * 4) * K )
    r = spm1d.stats.anova2(y, A, B, cov_model='iid').inference(0.05, method='perm', nperm=NPERM)
    assert len(r) == 3
    for res in r:
        assert res.method == 'perm'
        assert res.isparametric is False
        assert 'nperm' in res._extras


def test_multi_effect_1d_survives_rejecting_nothing():
    A2 = np.array( [0] * 12 + [1] * 12 )
    B2 = np.array( ([0] * 6 + [1] * 6) * 2 )
    S2 = np.array( list(range(6)) * 4 )
    sawnull = False
    for seed in range(6):
        y = _y1d(seed + 20)
        r = spm1d.stats.anova2rm(y, A2, B2, S2, cov_model='iid').inference(0.05, method='perm', nperm=NPERM)
        assert len(r) == 3
        sawnull |= not any( x.h0reject  for x in r )
    assert sawnull, 'no seed rejected nothing;  the guarded path was not exercised'


def test_a_real_1d_effect_is_found_by_permutation():
    y = _y1d(8)
    y[:J, 15:25] += 3.0
    A, S = _labels()
    r = spm1d.stats.anova1(y, A, cov_model='iid').inference(0.05, method='perm', nperm=200)
    assert r.h0reject
    assert len(r.clusters) >= 1


@pytest.mark.parametrize('name', ['hotellings', 'hotellings2', 'manova1', 'cca'])
def test_perm_runs_for_the_multivariate_procedures(name):
    rng = np.random.default_rng(9)
    y   = rng.normal(size=(20, 3))
    if name == 'hotellings':
        spm = spm1d.stats.hotellings(y)
    elif name == 'hotellings2':
        spm = spm1d.stats.hotellings2(y[:10], y[10:])
    elif name == 'manova1':
        with pytest.warns( SPM1DUserWarning, match='hotellings2' ):
            spm = spm1d.stats.manova1(y, np.array([0]*10 + [1]*10))
    else:
        spm = spm1d.stats.cca(y, np.arange(20.0))
    r = spm.inference(0.05, method='perm', nperm=NPERM)
    assert np.isfinite( float(np.ravel(r.zc)[0]) )


def test_two_tailed_null_is_the_max_of_the_absolute_field():
    from spm1d.prob._perm.permuters import get_permuter, _fold_and_max
    np.random.seed(0)
    y = rft1d.randn1d(6, 21, 6.0, pad=True)
    P = get_permuter('ttest', 1)(y, roi=None)
    P.dirn = 0
    P.build_pdf(-1)
    assert np.allclose( P.Z, np.abs(P.ZZ).max(axis=1) )     # folded
    P2 = get_permuter('ttest', 1)(y, roi=None)
    P2.dirn = 1
    P2.build_pdf(-1)
    assert np.allclose( P2.Z, P2.ZZ.max(axis=1) )           # not folded
    assert np.allclose( _fold_and_max(P.ZZ, 0), np.abs(P.ZZ).max(axis=1) )
    assert np.allclose( _fold_and_max(P.ZZ, 1), P.ZZ.max(axis=1) )


def test_two_tailed_threshold_uses_the_full_alpha():
    from spm1d.prob._perm.permuters import get_permuter
    from spm1d.prob._perm.probcalc1d import ProbCalc1DSingleStat
    np.random.seed(0)
    y   = rft1d.randn1d(8, 21, 6.0, pad=True)
    spm = spm1d.stats.ttest(y)
    P   = get_permuter('ttest', 1)(y, roi=None)
    P.dirn = 0
    P.build_pdf(-1)
    pc  = ProbCalc1DSingleStat('T', P, np.asarray(spm.z), 0.05, 0)
    Z   = np.sort( P.Z )
    k   = int( 0.05 * Z.size )
    assert np.isclose( pc.get_z_critical(), 0.5 * ( Z[-k] + Z[-(k+1)] ) )


def _eekhoff_data(n=4, seed=0):
    """Dataset from v0.4 issue #307."""
    np.random.seed(seed)
    y0 = np.random.randn(n, 101)
    y1 = np.random.randn(n, 101) + 2 * np.sin( np.linspace(0, 10, 101) )
    return spm1d.util.smooth(y0, 8), spm1d.util.smooth(y1, 8)


def test_the_two_tailed_bug_on_the_dataset_that_found_it():
    from spm1d.prob._perm.permuters import get_permuter
    y0, y1 = _eekhoff_data(n=4)
    P = get_permuter('ttest2', 1)(y1, y0, roi=None)
    P.dirn = 0
    P.build_pdf(-1)
    Z   = np.sort( P.Z )
    new = 0.5 * ( Z[-1] + Z[-2] )
    old = np.percentile( np.vstack( [P.ZZ, -P.ZZ] ).max(axis=1), 97.5, method='midpoint' )
    par = float( spm1d.stats.ttest2(y1, y0, cov_model='iid').inference(0.05, dirn=0).zc )
    assert np.isclose( old, 10.1554, atol=1e-3 )
    assert np.isclose( new, 12.6397, atol=1e-3 )
    assert np.isclose( par,  5.8874, atol=1e-3 )
    spmi = spm1d.stats.ttest2(y1, y0, cov_model='iid').inference(
                0.05, method='perm', nperm=-1, dirn=0)
    assert np.isclose( float(spmi.zc), new )


def test_the_bug_needs_all_three_criteria():
    from spm1d.prob._perm.permuters import get_permuter
    def ratio(n, dirn):
        y0, y1 = _eekhoff_data(n=n)
        P = get_permuter('ttest2', 1)(y1, y0, roi=None)
        P.dirn = dirn
        P.build_pdf(-1)
        pct = 95 if (dirn == 0) else 95
        new = np.percentile(P.Z, pct, method='midpoint')
        old = np.percentile(P.ZZ.max(axis=1), 97.5 if (dirn == 0) else 95,
                            method='midpoint')
        return old / new
    assert ratio(4, 0) > 1.5
    assert np.isclose( ratio(4, 1), 1.0 )
    assert ratio(6, 0) < 1.1


def _permuter(testname, *args):
    from spm1d.prob._perm.permuters import get_permuter
    return get_permuter(testname, 0)( _y0d(0), *args )


def test_a_subject_design_permutes_within_subjects():
    A, S = _labels()
    p    = _permuter('anova1rm', A, S)
    assert p.subject_positions is not None
    pos = [np.flatnonzero(S == u)  for u in np.unique(S)]
    for _ in range(50):
        ind = p._random_labels()
        assert sorted(ind.tolist()) == list(range(p.J))     # still a permutation
        for q in pos:
            assert np.unique( S[ ind[q] ] ).size == 1


def test_a_between_subject_design_permutes_freely():
    A, _ = _labels()
    p    = _permuter('anova1', A)
    assert p.subject_positions is None
    moved = any( not np.array_equal(p._random_labels(), np.arange(p.J))  for _ in range(20) )
    assert moved


def test_the_permutation_count_matches_the_scheme():
    from math import factorial
    A, S = _labels()
    p    = _permuter('anova1rm', A, S)
    ns   = np.unique(S).size
    per  = np.bincount(S)[0]
    assert p.nPermTotal == factorial(per) ** ns
    assert _permuter('anova1', A).nPermTotal == factorial(J * K) // factorial(J) ** K


def test_the_exhaustive_branch_enumerates_exactly_the_counted_set():
    from math import factorial
    from spm1d.prob._perm.permuters import get_permuter
    rng = np.random.default_rng( 0 )
    Au  = np.repeat( [0, 1, 2], [2, 2, 3] )
    p   = get_permuter( 'anova1', 0 )( rng.standard_normal( 7 ), Au )
    inds = [ tuple(ind)  for ind in p._all_labels() ]
    assert p.nPermTotal == factorial(7) // (2 * 2 * 6) == len(inds) == len(set(inds))
    S   = np.repeat( np.arange(4), 2 )
    Ab  = np.repeat( [0, 0, 1, 1], 2 )
    B   = np.tile( [0, 1], 4 )
    p   = get_permuter( 'anova2onerm', 0 )( rng.standard_normal( 8 ), Ab, B, S )
    inds = [ tuple(ind)  for ind in p._all_labels() ]
    assert p.nPermTotal == (factorial(4) // 4) * 2 ** 4 == len(inds) == len(set(inds))
    for ind in inds:
        assert all( np.unique( S[ list(ind) ][ S == s ] ).size == 1  for s in range(4) )
    from spm1d.prob._perm.permuters import PermuterMANOVA10D
    p   = PermuterMANOVA10D( rng.standard_normal( (6, 2) ), np.repeat( [0, 1, 2], 2 ) )
    inds = [ tuple(ind)  for ind in p._all_labels() ]
    assert p.nPermTotal == factorial(6) // 8 == len(inds) == len(set(inds))


def test_within_subject_permutation_alone_cannot_test_a_between_effect():
    from spm1d.prob._perm.calculators import CalculatorANOVA2onerm
    Ao, Bo, So = _labels_onerm2()
    calc = CalculatorANOVA2onerm(Ao, Bo, So)
    y    = _y0d(9)
    base = float( np.asarray(calc.get_test_stat(y)[0]).ravel()[0] )
    pos  = [np.flatnonzero(So == s)  for s in np.unique(So)]
    rng  = np.random.default_rng(0)
    for _ in range(25):
        ind = np.arange(y.size)
        for q in pos:
            ind[q] = rng.permutation(q)
        got = float( np.asarray(calc.get_test_stat(y[ind])[0]).ravel()[0] )
        assert got == pytest.approx(base, abs=1e-9)


@pytest.mark.parametrize('name', ['anova1', 'anova1rm'])
def test_the_0d_f_threshold_is_the_upper_percentile(name):
    from spm1d.prob._perm.permuters import get_permuter
    from spm1d.prob._perm.probcalc0d import ProbCalc0DSingleStat
    y  = _y0d(6)
    args = dict(anova1=_labels()[:1], anova1rm=_labels())[name]
    p  = get_permuter(name, 0)( y, *args )
    np.random.seed(0)
    p.build_pdf(NPERM)
    pc = ProbCalc0DSingleStat('F', p, 0.05, 0)
    assert pc.get_z_critical() == pytest.approx(
        np.percentile(p.Z, 95, method='midpoint') )


def test_the_0d_rejection_decision_agrees_with_the_p_value():
    y = _y0d(7)
    A, S = _labels()
    for fn in (lambda: spm1d.stats.anova1(y, A, cov_model='iid'),
               lambda: spm1d.stats.anova1rm(y, A, S, cov_model='iid'),
               lambda: spm1d.stats.ttest(y)):
        np.random.seed(0)
        r = fn().inference(0.05, method='perm', nperm=500)
        assert bool(r.h0reject) == (float(r.p) <= 0.05), (fn, float(r.p), r.h0reject)
