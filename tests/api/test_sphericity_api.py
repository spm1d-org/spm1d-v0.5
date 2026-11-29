'''
The sphericity diagnostic API.
'''

import numpy as np
import pytest

import spm1d
from spm1d.stats._diag import spher


def _rm(J=10, k=3, Q=None, seed=0):
    rng = np.random.default_rng(seed)
    y   = rng.normal(size=(J * k,) if (Q is None) else (J * k, Q))
    A   = np.array( sum([[i] * J  for i in range(k)], []) )
    S   = np.array( list(range(J)) * k )
    return y, A, S


def test_spher_is_not_exported():
    from spm1d.exceptions import SPM1DAttributeError
    assert 'spher' not in dir(spm1d.stats)
    with pytest.raises(SPM1DAttributeError, match='test_sphericity'):
        spm1d.stats.spher
    with pytest.raises(SPM1DAttributeError, match='test_eqvar'):
        spm1d.stats.eqvar
    with pytest.raises(SPM1DAttributeError, match='test_normality'):
        spm1d.stats.normality_residuals


def test_test_sphericity_is_a_real_method():
    from spm1d._results._base import _SPM
    assert callable( getattr(_SPM, 'test_sphericity', None) )
    assert _SPM.test_sphericity.__doc__


@pytest.mark.parametrize('Q', [None, 21])
def test_method_matches_the_private_test(Q):
    y, A, S = _rm(Q=Q)
    a = spm1d.stats.anova1rm(y, A, S).test_sphericity()
    b = spher.mauchly1(y, A, S)
    assert np.allclose( np.asarray(a.z), np.asarray(b.z) )
    assert np.isclose( float(a.p), float(b.p) )
    assert a.effect == 'A'


def test_method_works_for_a_keyword_call():
    y, A, S = _rm()
    a = spm1d.stats.anova1rm(y=y, A=A, SUBJ=S).test_sphericity()
    b = spher.mauchly1(y, A, S)
    assert np.isclose( float(a.p), float(b.p) )


def test_non_rm_design_raises_with_a_reason():
    from spm1d.exceptions import SPM1DError
    y, A, _ = _rm()
    for spm in (spm1d.stats.anova1(y, A), spm1d.stats.ttest(y)):
        with pytest.raises(SPM1DError) as e:
            spm.test_sphericity()
        msg = str(e.value).lower()
        assert 'repeated-measures' in msg
        assert 'sphericity' in msg


def test_the_method_exists_on_every_spm():
    y, A, S = _rm()
    for spm in (spm1d.stats.ttest(y), spm1d.stats.anova1(y, A),
                spm1d.stats.anova1rm(y, A, S)):
        assert hasattr(spm, 'test_sphericity')


def test_1d_small_sample_warning_reaches_the_user_through_the_method():
    y, A, S = _rm(J=5, Q=21, seed=3)
    with pytest.warns(UserWarning, match='caution'):
        spm1d.stats.anova1rm(y, A, S, cov_model='iid').test_sphericity()
