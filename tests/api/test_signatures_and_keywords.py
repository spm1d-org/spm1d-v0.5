'''
Procedure signatures and keyword calls.
'''

import inspect

import numpy as np
import pytest

import rft1d
import spm1d


def _y(J=10, Q=21, seed=0):
    np.random.seed(seed)
    return rft1d.randn1d(J, Q, 8.0, pad=True)


def test_ttest2_accepts_keywords():
    y = _y()
    assert spm1d.stats.ttest2(y0=y[:5], y1=y[5:]) is not None


def test_ttest_paired_accepts_keywords():
    y = _y()
    assert spm1d.stats.ttest_paired(y0=y[:5], y1=y[5:]) is not None


def test_ttest_and_regress_accept_keywords():
    y = _y()
    assert spm1d.stats.ttest(y=y) is not None
    assert spm1d.stats.regress(y=y, x=list(range(10))) is not None


def test_anova_procedures_accept_keywords():
    y = _y(12)
    A = np.array([0]*4 + [1]*4 + [2]*4)
    S = np.array(list(range(4)) * 3)
    assert spm1d.stats.anova1(y=y, A=A) is not None
    assert spm1d.stats.anova1rm(y=y, A=A, SUBJ=S, cov_model='iid') is not None


def test_keyword_and_positional_agree():
    y = _y()
    a = spm1d.stats.ttest2(y[:5], y[5:]).inference(0.05)
    b = spm1d.stats.ttest2(y0=y[:5], y1=y[5:]).inference(0.05)
    assert np.allclose(np.asarray(a.z), np.asarray(b.z))


PROCEDURES = ['ttest', 'ttest2', 'ttest_paired', 'regress',
              'anova1', 'anova1rm', 'anova2', 'anova2rm']


@pytest.mark.parametrize('name', PROCEDURES)
def test_signature_is_not_erased(name):
    fn  = getattr(spm1d.stats, name)
    sig = inspect.signature(fn)
    params = list(sig.parameters)
    assert params[:1] != ['args'], '%s shows (*args, **kwargs)' % name
    assert 'y' in params or 'y0' in params, (name, params)


@pytest.mark.parametrize('name', PROCEDURES)
def test_name_survives_decoration(name):
    assert getattr(spm1d.stats, name).__name__ == name


@pytest.mark.parametrize('name', PROCEDURES)
def test_every_procedure_has_a_docstring(name):
    doc = getattr(spm1d.stats, name).__doc__
    assert doc and doc.strip(), name


@pytest.mark.parametrize('name', PROCEDURES)
def test_docstrings_follow_the_house_style(name):
    doc = getattr(spm1d.stats, name).__doc__
    assert ':Parameters:' in doc, name
    assert ':Returns:' in doc, name


def test_every_public_callable_is_documented():
    undocumented = []
    for n in dir(spm1d.stats):
        if n.startswith('_'):
            continue
        obj = getattr(spm1d.stats, n)
        if callable(obj) and not (obj.__doc__ or '').strip():
            undocumented.append(n)
    assert undocumented == [], undocumented


def test_documented_parameters_exist_in_the_signature():
    import re
    for name in PROCEDURES:
        fn     = getattr(spm1d.stats, name)
        params = set(inspect.signature(fn).parameters)
        section = fn.__doc__.split(':Parameters:', 1)[-1].split(':Dimensions:', 1)[0]
        named  = set(re.findall(r'- \*(\w+)\* ---', section))
        assert named <= params, (name, sorted(named - params))


def test_first_parameter_is_named_consistently():
    for name in PROCEDURES:
        first = list(inspect.signature(getattr(spm1d.stats, name)).parameters)[0]
        assert first in ('y', 'y0'), (name, first)


def test_no_procedure_accepts_a_dead_gg_keyword():
    for name in PROCEDURES:
        params = inspect.signature(getattr(spm1d.stats, name)).parameters
        assert 'gg' not in params, name
    assert 'gg' not in inspect.signature(spm1d.stats.glm).parameters
