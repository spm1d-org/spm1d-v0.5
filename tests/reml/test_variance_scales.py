'''
Variance scales of the F statistic.
'''

import numpy as np
import pytest

import spm1d
from spm1d.exceptions import SPM1DError
from spm1d.stats._glm.fit import GLMFit


def _labels(k, ns):
    '''One-way repeated measures:  ns subjects, each at every level of A.'''
    A = np.asarray( list(range(k)) * ns )
    S = np.asarray( [s  for s in range(ns)  for _ in range(k)] )
    return A, S


def _z(spms):
    spms = spms if isinstance(spms, (list, tuple)) else [spms]
    return [float( np.asarray(s.z).ravel()[0] )  for s in spms]


@pytest.mark.parametrize('trMV,trRV', [(-22.7, 97.5), (22.4, -1.0),
                                       (0.0, 97.5), (22.4, 0.0),
                                       (-174.9, -391.5)])
def test_a_nonpositive_variance_scale_is_refused(trMV, trRV):
    with pytest.raises(SPM1DError):
        GLMFit._check_variance_scales(None, trMV, trRV)


def test_positive_scales_pass():
    assert GLMFit._check_variance_scales(None, 22.4, 97.5) is None


@pytest.mark.parametrize('bad', [np.nan, np.inf, -np.inf])
def test_a_nonfinite_covariance_estimate_is_refused(bad):
    V = np.eye(4)
    V[2, 1] = bad
    with pytest.raises(SPM1DError):
        GLMFit._check_variance_estimate(None, V)


@pytest.mark.parametrize('ns', [3, 4, 5])
def test_too_few_subjects_is_refused_at_the_design(ns):
    A, S = _labels(6, ns)
    y = np.random.default_rng(0).standard_normal( A.size )
    with pytest.raises(SPM1DError) as e:
        spm1d.stats.anova1rm(y, A, S, cov_model='unstructured')
    message = str(e.value)
    assert 'cov_model' in message
    assert str(ns) in message


@pytest.mark.filterwarnings('ignore::spm1d.exceptions.SPM1DNonSphericityWarning')
@pytest.mark.parametrize('k', [3, 4, 6])
def test_the_boundary_is_the_level_count(k):
    for ns in (k - 1, k):
        A, S = _labels(k, ns)
        y = np.random.default_rng(0).standard_normal( A.size )
        if ns < k:
            with pytest.raises(SPM1DError):
                spm1d.stats.anova1rm(y, A, S, cov_model='unstructured')
        else:
            try:
                spm1d.stats.anova1rm(y, A, S, cov_model='unstructured')
            except SPM1DError as exc:
                assert 'needs at least' not in str(exc), (k, ns)


def test_iid_is_unaffected_below_the_boundary():
    A, S = _labels(6, 4)
    y    = np.random.default_rng(0).standard_normal( A.size )
    z    = _z( spm1d.stats.anova1rm(y, A, S, cov_model='iid') )
    assert all( np.isfinite(v) and (v >= 0)  for v in z )


@pytest.mark.filterwarnings('ignore::RuntimeWarning')
def test_a_supported_design_never_returns_an_unusable_f():
    for k, ns in [(3, 6), (4, 8), (6, 7)]:
        A, S = _labels(k, ns)
        for seed in range(15):
            y = np.random.default_rng(seed).standard_normal( A.size )
            try:
                z = _z( spm1d.stats.anova1rm(y, A, S, cov_model='unstructured') )
            except SPM1DError as e:
                assert 'cov_model' in str(e)
                continue
            assert all( np.isfinite(v)  for v in z ), (k, ns, seed, z)
            assert min(z) >= 0, (k, ns, seed, z)


def test_a_singular_reml_iteration_is_reported_as_spm1derror(monkeypatch):
    from spm1d.stats._glm import reml as reml_module

    def singular(*args, **kwargs):
        raise np.linalg.LinAlgError('Singular matrix')

    monkeypatch.setattr(reml_module, 'reml', singular)
    A, S = _labels(3, 8)
    y = np.random.default_rng(0).standard_normal( A.size )
    with pytest.raises(SPM1DError) as e:
        spm1d.stats.anova1rm(y, A, S, cov_model='unstructured')
    assert 'cov_model' in str(e.value)
    assert 'singular' in str(e.value).lower()


@pytest.mark.parametrize('k,ns', [(3, 8), (4, 10)])
def test_the_guard_changes_nothing_that_was_already_valid(k, ns, monkeypatch):
    A, S = _labels(k, ns)
    compared = 0
    for seed in range(3):
        y = np.random.default_rng(seed).standard_normal( A.size )
        try:
            after = _z( spm1d.stats.anova1rm(y, A, S, cov_model='unstructured') )
        except SPM1DError:
            continue
        with monkeypatch.context() as m:
            m.setattr(GLMFit, '_check_variance_estimate', lambda self, V: None)
            m.setattr(GLMFit, '_check_variance_scales', lambda self, mv, rv: None)
            before = _z( spm1d.stats.anova1rm(y, A, S, cov_model='unstructured') )
        assert after == before, (k, ns, seed)
        assert min(after) >= 0, (k, ns, seed)
        compared += 1
    assert compared > 0, 'every fit was refused;  nothing compared'


def test_the_other_rm_designs_accept_no_covariance_model():
    import itertools
    A, B, S = [], [], []
    for s in range(8):
        for i, j in itertools.product(range(2), range(3)):
            A.append(i); B.append(j); S.append(s)
    A, B, S = [np.asarray(x)  for x in (A, B, S)]
    y = np.random.default_rng(0).standard_normal( A.size )
    spm1d.stats.anova2rm(y, A, B, S)                       # the default is iid
    with pytest.raises(SPM1DError) as e:
        spm1d.stats.anova2rm(y, A, B, S, cov_model='unstructured')
    assert 'subject-level error strata' in str(e.value)
    assert 'anova3rm' not in str(e.value)
