'''
The v0.4 normality entry points.
'''

import warnings

import numpy as np
import pytest

import spm1d


PROCS = ('ttest', 'ttest_paired', 'ttest2', 'regress',
         'anova1', 'anova1rm',
         'anova2', 'anova2nested', 'anova2onerm', 'anova2rm',
         'anova3', 'anova3nested', 'anova3onerm', 'anova3rm', 'anova3tworm')

def _y(J=12, Q=20, seed=0):
    return np.random.RandomState(seed).randn(J, Q)


@pytest.mark.parametrize('name', PROCS)
def test_every_v04_name_exists_in_all_three_namespaces(name):
    assert hasattr(spm1d.stats.normality, name)
    assert hasattr(spm1d.stats.normality.k2, name)
    assert hasattr(spm1d.stats.normality.sw, name)


def test_the_other_v04_names_exist():
    for name in ('residuals', 'dagostinoK2', 'shapirowilk', 'k2', 'sw'):
        assert hasattr(spm1d.stats.normality, name), name


def _warn_of(fn, *args, **kwargs):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        fn(*args, **kwargs)
    dep = [x for x in w if issubclass(x.category, DeprecationWarning)]
    assert dep, 'no DeprecationWarning was raised'
    return str(dep[0].message)


def test_the_warning_names_v06_and_the_replacement():
    msg = _warn_of(spm1d.stats.normality.ttest, _y())
    assert 'v0.6' in msg, 'the warning must say when the name goes away'
    assert 'spm1d.stats.ttest(...).test_normality()' in msg, 'it must name the replacement'


def test_the_warning_is_visible_under_default_filters():
    with warnings.catch_warnings(record=True) as w:
        warnings.resetwarnings()            # the interpreter's default state
        warnings.simplefilter('default')
        spm1d.stats.normality.ttest( _y() )
    assert any(issubclass(x.category, DeprecationWarning) for x in w), \
        'the deprecation is silent under default filters'


def test_the_shim_runs_and_returns_a_testable_object():
    y = _y()
    A = np.repeat(np.arange(3), 4)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        spm = spm1d.stats.normality.anova1(y, A)
        spmi = spm.inference(0.05)
    assert hasattr(spmi, 'h0reject')
    assert np.all( np.isfinite(np.asarray(spm.z, dtype=float)) )


def test_the_shim_matches_test_normality_on_the_same_fit():
    y = _y()
    A = np.repeat(np.arange(3), 4)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        a = spm1d.stats.normality.anova1(y, A)
    b = spm1d.stats.anova1(y, A).test_normality()
    assert np.asarray(a.z, dtype=float) == pytest.approx(
           np.asarray(b.z, dtype=float), abs=1e-12 )


def test_the_residual_names_route_to_the_private_test():
    from spm1d.stats._diag.normality import residuals
    r = _y()
    for fn in (spm1d.stats.normality.residuals, spm1d.stats.normality.k2.residuals,
               spm1d.stats.normality.dagostinoK2):
        with pytest.warns(DeprecationWarning, match='test_normality'):
            a = fn(r)
        assert np.allclose( a.z, residuals(r).z )
    with pytest.warns(DeprecationWarning, match='test_normality'):
        w, p = spm1d.stats.normality.shapirowilk(r)
    assert np.allclose( w, spm1d.util._normality.sw.residuals(r)[0] )


def test_the_namespace_does_not_leak_machinery():
    ns = set(spm1d.stats.normality.__all__)
    for leaked in ('appendargs', 'np', 'log', 'asarray', 'warnings'):
        assert leaked not in ns, '%s is exported from spm1d.stats.normality' % leaked
