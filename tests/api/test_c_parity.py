'''
Every v0.4 name in spm1d.stats.c exists and runs.
'''

import numpy as np
import pytest

import spm1d
import spm1d.stats.c as c


V4_NAMES = ('ttest', 'regress', 'anova1',
            'hotellings', 'cca', 'manova1',
            'anova1rm', 'anova2', 'anova2nested', 'anova2onerm', 'anova2rm',
            'anova3', 'anova3nested', 'anova3onerm', 'anova3rm', 'anova3tworm',
            'hotellings2', 'hotellings_paired', 'ttest2', 'ttest_paired')


def _rng():
    return np.random.default_rng(0)


def _cases():
    rng = _rng()
    out = {}

    J = 18
    out['ttest']   = (rng.normal(size=12), 0)
    out['regress'] = (rng.normal(size=12), np.arange(12.))
    out['anova1']  = (rng.normal(size=12), np.repeat([0, 1, 2], 4))

    A = np.tile([0, 1, 2], 6); S = np.repeat(np.arange(6), 3)
    out['anova1rm'] = (rng.normal(size=18), np.column_stack([A, S]))

    A = np.repeat([0, 1], 8); B = np.tile(np.repeat([0, 1], 4), 2)
    out['anova2'] = (rng.normal(size=16), np.column_stack([A, B]))

    A = np.repeat([0, 1], 12); B = np.repeat(np.arange(4), 6)
    out['anova2nested'] = (rng.normal(size=24), np.column_stack([A, B]))

    A = np.repeat([0, 1], 6); S = np.repeat(np.arange(6), 2)
    B = np.tile([0, 1], 6)
    out['anova2onerm'] = (rng.normal(size=12), np.column_stack([A, B, S]))

    A = np.tile([0, 0, 1, 1], 6); B = np.tile([0, 1, 0, 1], 6)
    S = np.repeat(np.arange(6), 4)
    out['anova2rm'] = (rng.normal(size=24), np.column_stack([A, B, S]))

    A = np.repeat([0, 1], 8); B = np.tile(np.repeat([0, 1], 4), 2)
    C = np.tile([0, 1], 8)
    out['anova3'] = (rng.normal(size=16), np.column_stack([A, B, C]))

    A = np.repeat([0, 1], 12); B = np.repeat(np.arange(4), 6)
    C = np.repeat(np.arange(8), 3)
    out['anova3nested'] = (rng.normal(size=24), np.column_stack([A, B, C]))

    A = np.repeat([0, 1], 12); B = np.tile(np.repeat([0, 1], 6), 2)
    S = np.repeat(np.arange(8), 3); C = np.tile([0, 1, 2], 8)
    out['anova3onerm'] = (rng.normal(size=24), np.column_stack([A, B, C, S]))

    A, B, C, S = [], [], [], []
    for s in range(4):
        for a in (0, 1):
            for b in (0, 1):
                for cc in (0, 1, 2):
                    A.append(a); B.append(b); C.append(cc); S.append(s)
    out['anova3rm'] = (rng.normal(size=len(A)),
                       np.column_stack([A, B, C, S]).astype(int))

    A, B, C, S = [], [], [], []
    sid = 0
    for a in (0, 1):
        for _ in range(4):
            for b in (0, 1):
                for cc in (0, 1):
                    A.append(a); B.append(b); C.append(cc); S.append(sid)
            sid += 1
    out['anova3tworm'] = (rng.normal(size=len(A)),
                          np.column_stack([A, B, C, S]).astype(int))
    return out


CASES = _cases()


def test_every_v04_name_is_present():
    missing = [n for n in V4_NAMES if not callable(getattr(c, n, None))]
    assert missing == [], 'missing from spm1d.stats.c: %s' % missing


def test_the_uniform_signature_is_addressable_by_name():
    for n in V4_NAMES:
        f = eval('spm1d.stats.c.%s' % n)
        assert callable(f)


@pytest.mark.parametrize('name', sorted(CASES))
def test_it_runs_through_the_uniform_call(name):
    y, x = CASES[name]
    r    = getattr(c, name)(y, x)
    assert r is not None


def test_normality_takes_an_ignored_x():
    rng = _rng()
    y   = rng.normal(size=(12, 21))
    a   = c.normality(y)
    b   = c.normality(y, np.repeat([0, 1], 6))
    assert np.allclose(np.asarray(a.z, float), np.asarray(b.z, float))


def test_ttest_paired_calls_ttest_paired():
    rng = _rng()
    y0, y1 = rng.normal(size=(8, 21)), rng.normal(size=(8, 21))
    y  = np.vstack([y0, y1]); x = np.repeat([0, 1], 8)
    a  = c.ttest_paired(y, x)
    b  = spm1d.stats.ttest_paired(y0, y1)
    assert type(a) is type(b)
    assert np.allclose(np.asarray(a.z, float), np.asarray(b.z, float))
    d  = spm1d.stats.ttest(y0 - y1, 0)
    assert np.allclose(np.asarray(a.z, float), np.asarray(d.z, float))


@pytest.mark.parametrize('name', ['hotellings2', 'hotellings_paired'])
def test_the_multivariate_group_split_runs(name):
    rng = _rng()
    y   = rng.normal(size=(16, 3))
    x   = np.repeat([0, 1], 8)
    assert getattr(c, name)(y, x) is not None


def test_the_group_split_refuses_a_wrong_group_count():
    from spm1d.exceptions import SPM1DError
    rng = _rng()
    y   = rng.normal(size=12)
    with pytest.raises(SPM1DError, match='two groups'):
        c.ttest2(y, np.repeat([0, 1, 2], 4))
