'''
Array-like input is coerced to arrays.
'''

import numpy as np
import pytest

import spm1d
from spm1d.stats._argchecks import SPM1DError, asarray


def _y(J=10, Q=21, seed=0):
    return np.random.default_rng(seed).normal(size=(J, Q))


def test_every_public_entry_point_takes_a_list():
    y  = list( np.random.default_rng(0).normal(size=12) )
    A  = [0] * 4 + [1] * 4 + [2] * 4
    calls = [
        ('ttest',               lambda: spm1d.stats.ttest(y)),
        ('ttest2',              lambda: spm1d.stats.ttest2(y[:6], y[6:], cov_model='iid')),
        ('regress',             lambda: spm1d.stats.regress(y, list(range(12)))),
        ('anova1',              lambda: spm1d.stats.anova1(y, A, cov_model='iid')),
        ('ancova',              lambda: spm1d.stats.ancova(y, A, list(range(12)))),
        ('ci_onesample',        lambda: spm1d.stats.ci_onesample(y, 0.05)),
        ('ci_twosample',        lambda: spm1d.stats.ci_twosample(y[:6], y[6:], 0.05)),
        ('ci_pairedsample',     lambda: spm1d.stats.ci_pairedsample(y[:6], y[6:], 0.05)),
        ('test_normality',      lambda: spm1d.stats.ttest(y).test_normality()),
    ]
    failed = []
    for name, call in calls:
        try:
            call()
        except Exception as e:
            failed.append('%s: %s: %s' % (name, type(e).__name__, str(e).split('\n')[0][:60]))
    assert not failed, 'list input rejected by:\n  ' + '\n  '.join(failed)


def test_ndarray_passes_through_unchanged():
    y = _y()
    assert asarray(y) is y


def test_masked_array_keeps_its_mask():
    y = np.ma.masked_array(_y(), np.zeros((10, 21), dtype=bool))
    out = asarray(y)
    assert isinstance(out, np.ma.MaskedArray)
    assert out is y


def test_scalars_and_none_pass_through():
    for x in (None, 0, 1.5, True, np.float64(2.0)):
        assert asarray(x) is x


def test_list_and_tuple_are_coerced():
    y = _y()
    for x in (y.tolist(), tuple(map(tuple, y.tolist()))):
        out = asarray(x)
        assert isinstance(out, np.ndarray)
        assert out.shape == y.shape


def test_ragged_input_raises_readably():
    with pytest.raises(SPM1DError) as e:
        asarray([[1.0, 2, 3], [1, 2]], 'y')
    assert 'numeric array' in str(e.value)


def test_every_procedure_accepts_lists():
    y = _y(12, 21)
    A = [0]*4 + [1]*4 + [2]*4
    S = list(range(4)) * 3
    x = list(range(12))

    cases = {
        'ttest':        lambda: spm1d.stats.ttest(y.tolist()),
        'ttest2':       lambda: spm1d.stats.ttest2(y[:6].tolist(), y[6:].tolist()),
        'ttest_paired': lambda: spm1d.stats.ttest_paired(y[:6].tolist(), y[6:].tolist()),
        'regress':      lambda: spm1d.stats.regress(y, x),
        'anova1':       lambda: spm1d.stats.anova1(y.tolist(), A),
        'anova1rm':     lambda: spm1d.stats.anova1rm(y.tolist(), A, S, cov_model='iid'),   # four subjects: the default correction warns
    }
    for name, fn in cases.items():
        out = fn()
        assert out is not None, name


def test_list_and_array_give_identical_results():
    y = _y(12, 21)
    A = np.array([0]*4 + [1]*4 + [2]*4)
    a = spm1d.stats.anova1(y, A).inference(0.05)
    b = spm1d.stats.anova1(y.tolist(), A.tolist()).inference(0.05)
    assert np.allclose(np.asarray(a.z), np.asarray(b.z))
    assert float(a.zc) == pytest.approx(float(b.zc))


def test_tuple_input_works_too():
    y = _y(10, 21)
    assert spm1d.stats.ttest(tuple(map(tuple, y.tolist()))) is not None


def test_0d_list_input():
    spm = spm1d.stats.ttest([1.0, 2, 3, 4, 5, 2, 3, 4])
    assert spm.dim == 0


def test_non_numeric_is_refused_readably():
    with pytest.raises(SPM1DError) as e:
        spm1d.stats.ttest([['a', 'b'], ['c', 'd']])
    assert 'numeric' in str(e.value)


def test_ragged_is_refused_readably():
    with pytest.raises(SPM1DError):
        spm1d.stats.ttest([[1.0, 2, 3], [1, 2]])


def test_non_arraylike_is_refused_readably():
    with pytest.raises(SPM1DError) as e:
        spm1d.stats.ttest({'a': 1})
    assert 'must be a numpy array' in str(e.value) and 'dict' in str(e.value)


def test_cov_model_list_is_not_coerced():
    from spm1d.stats._argchecks import asarray_args
    QQ = [np.eye(4), np.diag([1.0, 1, 0, 0])]
    _, kw = asarray_args((), dict(cov_model=QQ))
    assert kw['cov_model'] is QQ
