'''
Inference methods available for 0D and 1D data.
'''

import numpy as np
import pytest

import rft1d
import spm1d
from spm1d.prob._methods import METHODS_0D, METHODS_1D, check_method


def _spm(dim):
    np.random.seed(0)
    y = rft1d.randn1d(12, 101, 20.0, pad=True)
    y[:, 35:65] += 1.6
    return spm1d.stats.ttest(y if dim == 1 else y[:, 50])


def test_vocabularies_are_disjoint_except_for_perm():
    assert set(METHODS_0D) & set(METHODS_1D) == {'perm'}


@pytest.mark.parametrize('method', METHODS_0D)
def test_check_method_accepts_valid_0d(method):
    check_method(method, 0)


@pytest.mark.parametrize('method', METHODS_1D)
def test_check_method_accepts_valid_1d(method):
    check_method(method, 1)


@pytest.mark.parametrize('method', ['rft', 'fdr', 'bonf', 'uncorr'])
def test_field_methods_are_refused_for_0d(method):
    with pytest.raises(ValueError) as e:
        _spm(0).inference(0.05, method=method)
    msg = str(e.value)
    assert 'cannot be used for 0D data' in msg
    assert 'method="param"' in msg           # says what to use instead
    assert 'Unknown' not in msg              # not conflated with a typo


def test_param_is_refused_for_1d():
    with pytest.raises(ValueError) as e:
        _spm(1).inference(0.05, method='param')
    msg = str(e.value)
    assert 'cannot be used for 1D data' in msg
    assert 'rft' in msg


@pytest.mark.parametrize('dim', [0, 1])
def test_unknown_method_is_reported_as_unknown(dim):
    with pytest.raises(ValueError) as e:
        _spm(dim).inference(0.05, method='nonsense')
    msg = str(e.value)
    assert 'Unknown inference method' in msg
    assert 'cannot be used' not in msg


def test_all_valid_methods_still_run():
    s0, s1 = _spm(0), _spm(1)
    for m in METHODS_0D:
        kw = dict(nperm=100) if m == 'perm' else {}
        assert isinstance(s0.inference(0.05, method=m, **kw).h0reject, bool), m
    for m in METHODS_1D:
        kw = dict(nperm=100) if m == 'perm' else {}
        assert isinstance(s1.inference(0.05, method=m, **kw).h0reject, bool), m


def test_bonf_is_the_classical_bonferroni_correction():
    from scipy import stats
    np.random.seed( 0 )
    y  = rft1d.randn1d( 10, 101, 2 )                       # a very rough field
    t  = spm1d.stats.ttest( y )
    tb = t.inference( 0.05, method='bonf' )                 # two-tailed by default
    assert tb.zc == pytest.approx( stats.t.isf( 0.025 / 101, 9 ) )
    z  = np.abs( np.asarray( tb.z ) )
    assert np.allclose( np.asarray( tb.p_point ), np.minimum( 1, 101 * 2 * stats.t.sf( z, 9 ) ) )
    tr = t.inference( 0.05, method='rft' )
    assert tr.zc <= tb.zc + 1e-6
    F  = spm1d.stats.anova1( y, np.repeat( [0, 1, 2], [4, 3, 3] ), cov_model='iid' ).inference( 0.05, method='bonf' )
    assert F.zc == pytest.approx( stats.f.isf( 0.05 / 101, 2, 7 ) )
    assert spm1d.prob.p_critical_bonf( 0.05, 20 ) == pytest.approx( 0.0025 )
    assert spm1d.prob.p_corrected_bonf( 0.03, 8 ) == pytest.approx( 0.24 )
