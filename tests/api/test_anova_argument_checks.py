'''
Argument checks for the anova procedures.
'''

import numpy as np
import pytest

import spm1d
from spm1d.exceptions import SPM1DError


J  = 24
A3 = np.repeat(np.arange(3), 8)
B2 = np.tile(np.arange(2), 12)
C2 = np.tile(np.repeat([0, 1], 2), 6)
S8 = np.tile(np.arange(8), 3)


def _y():
    return np.random.RandomState(0).randn(J)


PROCS = [
    ('anova1',       (A3,),              None),
    ('anova1rm',     (A3, S8),           'SUBJ'),
    ('anova2',       (A3, B2),           None),
    ('anova2nested', (A3, B2),           None),
    ('anova2rm',     (A3, B2, S8),       'SUBJ'),
    ('anova2onerm',  (A3, B2, S8),       'SUBJ'),
    ('anova3',       (A3, B2, C2),       None),
    ('anova3nested', (A3, B2, C2),       None),
    ('anova3rm',     (A3, B2, C2, S8),   'SUBJ'),
    ('anova3onerm',  (A3, B2, C2, S8),   'SUBJ'),
    ('anova3tworm',  (A3, B2, C2, S8),   'SUBJ'),
]


@pytest.mark.parametrize('name,args,subj', PROCS)
def test_every_anova_is_wired_to_a_checker(name, args, subj):
    from spm1d.stats import _argchecks
    assert hasattr(_argchecks, 'Checker%s' % name.upper()), \
        'no Checker%s' % name.upper()


@pytest.mark.parametrize('name,args,subj', PROCS)
def test_a_two_dimensional_factor_is_refused(name, args, subj):
    bad = (args[0].reshape(8, 3),) + args[1:]
    with pytest.raises(SPM1DError):
        getattr(spm1d.stats, name)( _y(), *bad, cov_model='iid' )


@pytest.mark.parametrize('name,args,subj', PROCS)
def test_a_single_level_factor_is_refused(name, args, subj):
    bad = (np.zeros(J, dtype=int),) + args[1:]
    with pytest.raises(SPM1DError):
        getattr(spm1d.stats, name)( _y(), *bad, cov_model='iid' )


@pytest.mark.parametrize('name,args,subj', PROCS)
def test_a_length_mismatch_is_refused(name, args, subj):
    with pytest.raises(SPM1DError):
        getattr(spm1d.stats, name)( _y()[:20], *args, cov_model='iid' )


@pytest.mark.parametrize('name,args,subj',
                         [p for p in PROCS if p[2] is not None])
def test_the_subject_message_says_subject(name, args, subj):
    bad = args[:-1] + (np.zeros(J, dtype=int),)
    with pytest.raises(SPM1DError, match='[Oo]nly one subject'):
        getattr(spm1d.stats, name)( _y(), *bad, cov_model='iid' )


@pytest.mark.parametrize('name,args,subj',
                         [p for p in PROCS if p[2] is not None])
def test_a_keyword_call_reaches_the_checker(name, args, subj):
    kw = dict( zip(['A', 'B', 'C'], args[:-1]) )
    kw[subj] = np.zeros(J, dtype=int)
    with pytest.raises(SPM1DError, match='[Oo]nly one subject'):
        getattr(spm1d.stats, name)( y=_y(), cov_model='iid', **kw )


def test_a_two_level_anova1_still_warns():
    with pytest.warns(UserWarning, match='two-sample t test'):
        spm1d.stats.anova1( _y(), np.repeat([0, 1], 12), cov_model='iid' )


def _ancova_args(J=12):
    rng = np.random.default_rng(0)
    return rng.standard_normal(J), np.array([0, 1, 2] * (J // 3)), rng.standard_normal(J)


def test_ancova_still_runs():
    y, A, x = _ancova_args()
    assert np.ndim( spm1d.stats.ancova(y, A, x).z ) == 0


def test_ancova_accepts_lists():
    y, A, x = _ancova_args()
    a = spm1d.stats.ancova( list(y), list(A), list(x) ).z
    b = spm1d.stats.ancova( y, A, x ).z
    assert a == pytest.approx( b )


def test_ancova_accepts_a_2d_covariate_array():
    y, A, _ = _ancova_args()
    assert np.ndim( spm1d.stats.ancova( y, A, np.random.RandomState(0).randn(12, 2) ).z ) == 0


def test_ancova_refuses_a_3d_covariate():
    y, A, _ = _ancova_args()
    with pytest.raises(SPM1DError, match='"x" must be a'):
        spm1d.stats.ancova( y, A, np.random.randn(12, 2, 2) )


def test_ancova_refuses_a_2d_factor():
    y, _, x = _ancova_args()
    with pytest.raises(SPM1DError, match='"A" must be one-dimensional'):
        spm1d.stats.ancova( y, np.zeros((12, 2)), x )


def test_ancova_refuses_a_single_level_factor():
    y, _, x = _ancova_args()
    with pytest.raises(SPM1DError, match='only one level'):
        spm1d.stats.ancova( y, np.zeros(12), x )


def test_ancova_refuses_a_length_mismatch():
    y, A, _ = _ancova_args()
    with pytest.raises(SPM1DError, match='"y" has 12 observations but "x" has 13'):
        spm1d.stats.ancova( y, A, np.random.randn(13) )


@pytest.mark.parametrize('proc,args,names', [
    ('ancova',  lambda y, A, x: (y, A, np.random.randn(13)),   ('y', 'x')),
    ('ancova',  lambda y, A, x: (y, np.array([0, 1] * 4), x),  ('y', 'A')),
    ('anova1',  lambda y, A, x: (y, np.array([0, 1] * 4)),     ('y', 'A')),
    ('regress', lambda y, A, x: (y, np.random.randn(13)),      ('y', 'x')),
])
def test_length_mismatch_names_both_arguments(proc, args, names):
    y, A, x = _ancova_args()
    with pytest.raises(SPM1DError) as e:
        getattr(spm1d.stats, proc)( *args(y, A, x) )
    msg = str( e.value )
    assert '"%s"' % names[0] in msg and '"%s"' % names[1] in msg
    assert '(J,Q) arrays' not in msg


def test_ancova_refuses_an_unknown_cov_model():
    y, A, x = _ancova_args()
    with pytest.raises(SPM1DError, match='Unknown cov_model'):
        spm1d.stats.ancova( y, A, x, cov_model='nope' )


UNCHECKED = set()


def _data_procedures():
    import inspect
    import spm1d.stats as S
    out = []
    for name in dir(S):
        fn = getattr(S, name)
        if (not callable(fn)) or name.startswith('_') or not hasattr(fn, '__wrapped__'):
            continue
        params = set( inspect.signature(fn).parameters )
        if params & {'y', 'y0', 'yA', 'r'}:
            out.append(name)
    return out


def test_every_hypothesis_test_is_wired_to_a_checker():
    import spm1d.stats as S
    unwired = [n for n in _data_procedures()
               if (n not in UNCHECKED)
               and not hasattr(S._argchecks, 'Checker%s' % n.upper())]
    assert unwired == [], 'procedures with no Checker: %s' % unwired


def test_the_unchecked_set_has_not_grown():
    import spm1d.stats as S
    found = {n for n in _data_procedures()
             if not hasattr(S._argchecks, 'Checker%s' % n.upper())}
    assert found == UNCHECKED, (
        'the set of unvalidated procedures changed: %s' % (found ^ UNCHECKED) )


def test_at_least_the_expected_number_of_procedures_are_wired():
    assert len( _data_procedures() ) - len( UNCHECKED ) == 28


@pytest.mark.parametrize('proc,bad,name', [
    ('ancova',  'x', 'x'),
    ('ancova',  'A', 'A'),
    ('ancova',  'y', 'y'),
    ('anova1',  'A', 'A'),
    ('regress', 'x', 'x'),
])
def test_non_finite_names_the_argument_it_is_in(proc, bad, name):
    y, A, x = _ancova_args()
    d = {'y': y, 'A': A, 'x': x}
    d[bad] = np.r_[ np.nan, d[bad][1:] ]
    args = {'ancova' : (d['y'], d['A'], d['x']),
            'anova1' : (d['y'], d['A']),
            'regress': (d['y'], d['x'])}[proc]
    with pytest.raises(SPM1DError, match='"%s" contains 1 non-finite' % name):
        getattr(spm1d.stats, proc)( *args )
