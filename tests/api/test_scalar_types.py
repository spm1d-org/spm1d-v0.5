'''
User-facing scalars are Python scalars.
'''

import warnings

import numpy as np
import pytest

import rft1d
import spm1d


def _cases():
    np.random.seed(0)
    y1 = rft1d.randn1d(12, 101, 20.0, pad=True)
    y1[:, 35:65] += 1.6
    y0 = rft1d.randn1d(10, 101, 20.0, pad=True)      # null
    g  = spm1d.rng.ANOVA1RM(3, nsubj=8, Q=51, fwhm=15, seed=0)
    ya, A, S = g.random().astuple()
    return [
        ('ttest 1D, effect',  spm1d.stats.ttest(y1)),
        ('ttest 1D, null',    spm1d.stats.ttest(y0)),
        ('anova1rm 1D',       spm1d.stats.anova1rm(ya, A, S)),
    ]


def _cases_0d():
    np.random.seed(0)
    y1 = rft1d.randn1d(12, 101, 20.0, pad=True)
    y1[:, 35:65] += 1.6
    return [('ttest 0D, effect', spm1d.stats.ttest(y1[:, 50])),
            ('ttest 0D, null',   spm1d.stats.ttest(y1[:, 5]))]


@pytest.mark.parametrize('method', ['rft', 'bonf', 'fdr', 'uncorr'])
def test_h0reject_is_a_python_bool_1d(method):
    for label, spm in _cases():
        h = spm.inference(0.05, method=method).h0reject
        assert isinstance(h, bool), (label, method, type(h))
        assert (h is True) or (h is False), (label, method)


@pytest.mark.parametrize('method', ['param', 'perm'])
def test_h0reject_is_a_python_bool_0d(method):
    for label, spm in _cases_0d():
        kw = dict(nperm=200) if method == 'perm' else {}
        h  = spm.inference(0.05, method=method, **kw).h0reject
        assert isinstance(h, bool), (label, method, type(h))
        assert (h is True) or (h is False), (label, method)


def test_h0reject_is_not_a_numpy_bool():
    h = spm1d.stats.ttest( _cases()[0][1].fit.y ).inference(0.05).h0reject
    assert not isinstance(h, np.bool_) or isinstance(h, bool)
    assert type(h) is bool


def test_no_public_attribute_returns_a_numpy_bool():
    import warnings
    from spm1d.exceptions import SPM1DDeprecationWarning
    leaks = []
    for label, spm in _cases():
        for obj, oname in [(spm, 'spm'), (spm.inference(0.05), 'spmi')]:
            for a in sorted(x for x in dir(obj) if not x.startswith('_')):
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter('ignore', SPM1DDeprecationWarning)
                        v = getattr(obj, a)
                except Exception:
                    continue                      # properties that need args
                if isinstance(v, np.bool_) and not isinstance(v, bool):
                    leaks.append('%s.%s (%s)' % (oname, a, label))
    assert not leaks, 'numpy bool leaked from: ' + ', '.join(leaks)


def test_numeric_scalars_at_least_behave_as_their_python_types():
    spmi = _cases()[0][1].inference(0.05)
    assert isinstance(float(spmi.zc), float)
    assert isinstance(spmi.alpha, float)
    assert isinstance(spmi.nclusters, int)


def _cases_ci_0d():
    rng = np.random.default_rng(0)
    yA  = rng.normal(loc=2.0, size=12)
    yB  = rng.normal(loc=0.5, size=12)
    yC  = rng.normal(loc=0.5, size=9)
    return [('ci_onesample',    spm1d.stats.ci_onesample(yA, 0.05, 0.0)),
            ('ci_pairedsample', spm1d.stats.ci_pairedsample(yA, yB, 0.05)),
            ('ci_twosample',    spm1d.stats.ci_twosample(yA, yC, 0.05))]


def test_ci_0d_values_are_python_floats():
    for label, ci in _cases_ci_0d():
        bounds = ci.ci if (ci.ci is not None) else ci.ciA
        for name, x in [('hc', ci.hc), ('datum_value', ci._datum_value),
                        ('ci[0]', bounds[0]), ('ci[1]', bounds[1])]:
            assert not isinstance(x, np.ndarray), (label, name, type(x).__name__)
            assert isinstance(x, float), (label, name, type(x).__name__)


def test_ci_0d_repr_makes_no_deprecated_conversion():
    for label, ci in _cases_ci_0d():
        with warnings.catch_warnings():
            warnings.simplefilter('error', DeprecationWarning)
            repr( ci )
