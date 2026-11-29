'''
The spm1d.stats.nonparam redirects.
'''

import numpy as np
import pytest

import spm1d


PERM = ('anova1', 'anova1rm', 'anova2', 'anova2nested', 'anova2onerm',
        'anova2rm', 'anova3', 'anova3nested', 'anova3onerm', 'anova3tworm',
        'anova3rm', 'regress', 'ttest', 'ttest_paired', 'ttest2',
        'cca', 'hotellings', 'hotellings_paired', 'hotellings2', 'manova1')

CI   = ('ci_onesample', 'ci_pairedsample', 'ci_twosample')


def test_the_module_is_reachable():
    assert hasattr(spm1d.stats, 'nonparam')


def test_every_v04_name_is_present():
    missing = [n for n in PERM + CI
               if not callable(getattr(spm1d.stats.nonparam, n, None))]
    assert missing == [], missing


@pytest.mark.parametrize('name', PERM + CI)
def test_it_raises_rather_than_returning_something_wrong(name):
    with pytest.raises(NotImplementedError):
        getattr(spm1d.stats.nonparam, name)()


@pytest.mark.parametrize('name', PERM)
def test_the_procedures_name_the_perm_route(name):
    with pytest.raises(NotImplementedError) as e:
        getattr(spm1d.stats.nonparam, name)()
    msg = str(e.value)
    assert name in msg                       # it says which one you called
    assert 'method' in msg and 'perm' in msg
    assert 'cov_model' in msg


@pytest.mark.parametrize('name', CI)
def test_the_intervals_do_not_point_at_a_hypothesis_test(name):
    with pytest.raises(NotImplementedError) as e:
        getattr(spm1d.stats.nonparam, name)()
    msg = str(e.value)
    assert 'not ported' in msg and 'no equivalent' in msg
    assert "method='perm'" not in msg
    assert ('spm1d.stats.%s' % name) in msg  # the parametric one, which exists
    assert callable(getattr(spm1d.stats, name))


def test_the_route_the_redirect_names_actually_works():
    rft1d = pytest.importorskip('rft1d')
    np.random.seed(0)
    y   = rft1d.randn1d(10, 21, 8.0, pad=True)
    spm = spm1d.stats.ttest(y, 0)
    assert spm.inference(0.05, method='perm', nperm=50) is not None
    y0, y1 = y, rft1d.randn1d(8, 21, 8.0, pad=True)
    from spm1d.exceptions import SPM1DError
    A, B = np.repeat([0, 1], 5), np.tile([0, 1], 5)
    with pytest.raises(SPM1DError, match='covariance model'):
        spm1d.stats.anova2(y, A, B).inference(0.05, method='perm', nperm=50)
    assert spm1d.stats.ttest2(y0, y1).inference(0.05, method='perm', nperm=50) is not None
    ok = spm1d.stats.ttest2(y0, y1, cov_model='iid')
    assert ok.inference(0.05, method='perm', nperm=50) is not None


def test_the_names_are_not_all_the_same_object():
    fs = [getattr(spm1d.stats.nonparam, n)  for n in PERM + CI]
    assert len(set(map(id, fs))) == len(fs)
    for n in PERM + CI:
        assert getattr(spm1d.stats.nonparam, n).__name__ == n
