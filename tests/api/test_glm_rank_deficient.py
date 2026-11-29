'''
t contrasts on rank-deficient designs.
'''

import numpy as np
import pytest

import spm1d


def _over_parameterised(J=20):
    '''Intercept plus one dummy per group: rank J-deficient by one.'''
    g = np.array([0] * (J // 2) + [1] * (J // 2))
    X = np.column_stack([np.ones(J), (g == 0) * 1.0, (g == 1) * 1.0])
    return X, g


def _z(spm):
    spm = spm[0] if hasattr(spm, '__iter__') else spm
    return float(np.ravel(spm.z)[0])


def _df(spm):
    spm = spm[0] if hasattr(spm, '__iter__') else spm
    return tuple(float(v) for v in np.ravel(spm.df))


def test_the_design_really_is_rank_deficient():
    X, _ = _over_parameterised()
    assert np.linalg.matrix_rank(X) < X.shape[1]


@pytest.mark.parametrize('seed', range(5))
def test_a_t_contrast_does_not_raise(seed):
    X, _ = _over_parameterised()
    y    = np.random.default_rng(seed).standard_normal(X.shape[0])
    spm  = spm1d.stats.glm(y, X, np.array([0.0, 1.0, -1.0]))
    assert np.isfinite( _z(spm) )


@pytest.mark.parametrize('seed', range(5))
def test_it_equals_the_full_rank_answer(seed):
    X, g = _over_parameterised()
    J    = X.shape[0]
    y    = np.random.default_rng(seed).standard_normal(J)
    t    = _z( spm1d.stats.glm(y, X, np.array([0.0, 1.0, -1.0])) )
    ref  = _z( spm1d.stats.ttest2(y[:J // 2], y[J // 2:], cov_model="iid") )
    assert t == pytest.approx(ref, rel=1e-12)


@pytest.mark.parametrize('seed', range(5))
def test_t_squared_equals_the_f_on_the_same_contrast(seed):
    X, _ = _over_parameterised()
    y    = np.random.default_rng(seed).standard_normal(X.shape[0])
    t    = _z( spm1d.stats.glm(y, X, np.array([0.0, 1.0, -1.0])) )
    F    = _z( spm1d.stats.glm(y, X, np.array([[0.0], [1.0], [-1.0]])) )
    assert t ** 2 == pytest.approx(F, rel=1e-12)


def test_the_residual_df_account_for_the_deficiency():
    X, _ = _over_parameterised()
    y    = np.random.default_rng(0).standard_normal(X.shape[0])
    spm  = spm1d.stats.glm(y, X, np.array([0.0, 1.0, -1.0]))
    assert _df(spm)[1] == X.shape[0] - np.linalg.matrix_rank(X)


@pytest.mark.parametrize('name,cols,c', [
    ('intercept',  1, [1.0]),
    ('two group',  2, [1.0, -1.0]),
    ('regression', 2, [1.0, 0.0]),
])
@pytest.mark.parametrize('seed', range(3))
def test_full_rank_designs_are_unchanged(name, cols, c, seed):
    J   = 24
    rng = np.random.default_rng(999)
    if cols == 1:
        X = np.ones((J, 1))
    elif name == 'two group':
        g = np.array([0] * 12 + [1] * 12)
        X = np.column_stack([(g == 0) * 1.0, (g == 1) * 1.0])
    else:
        X = np.column_stack([rng.standard_normal(J), np.ones(J)])
    c   = np.asarray(c)
    y   = np.random.default_rng(seed).standard_normal(J)
    t   = _z( spm1d.stats.glm(y, X, c) )
    Xi  = np.linalg.pinv(X)
    b   = Xi @ y
    e   = y - X @ b
    s2  = (e ** 2).sum() / (J - np.linalg.matrix_rank(X))
    ref = (c @ b) / (np.sqrt(s2 * (c @ np.linalg.inv(X.T @ X) @ c))
                     + np.finfo(float).eps)
    assert t == pytest.approx(ref, rel=1e-13)


def test_a_non_estimable_contrast_is_refused():
    from spm1d.exceptions import SPM1DError
    X, _ = _over_parameterised()
    y    = np.random.default_rng(0).standard_normal(X.shape[0])
    with pytest.raises(SPM1DError) as e:
        spm1d.stats.glm(y, X, np.array([0.0, 1.0, 0.0]))
    assert 'estimable' in str(e.value)


def test_a_constant_regressor_is_refused():
    from spm1d.exceptions import SPM1DError
    y = np.random.default_rng(0).standard_normal(12)
    with pytest.raises(SPM1DError):
        spm1d.stats.regress(y, np.ones(12))


@pytest.mark.parametrize('seed', range(3))
def test_estimability_never_fires_on_a_full_rank_design(seed):
    J   = 24
    rng = np.random.default_rng(999)
    X   = np.column_stack([rng.standard_normal(J), np.ones(J)])
    y   = np.random.default_rng(seed).standard_normal(J)
    for c in ([1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.3, -2.0]):
        assert np.isfinite( _z( spm1d.stats.glm(y, X, np.asarray(c)) ) )
