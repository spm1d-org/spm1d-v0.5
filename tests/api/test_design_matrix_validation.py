'''
Validation of user-supplied design matrices.
'''

import numpy as np
import pytest

import spm1d
from spm1d.exceptions import SPM1DError


J = 12


def _y():
    return np.random.RandomState(0).randn(J)


def _X():
    X = np.ones((J, 2))
    X[:, 0] = np.arange(J)
    return X


C = np.array([1.0, 0.0])


def test_a_proper_design_still_works():
    assert np.isfinite( float(np.ravel( spm1d.stats.glm(_y(), _X(), C).z )[0]) )


def test_a_nested_list_is_accepted():
    a = float(np.ravel( spm1d.stats.glm(_y(), _X(), C).z )[0])
    b = float(np.ravel( spm1d.stats.glm(_y(), _X().tolist(), C).z )[0])
    assert a == pytest.approx(b)


@pytest.mark.parametrize('bad,fragment', [
    (np.arange(J, dtype=float),              'X[:, None]'),
    (np.ones((J, 2, 2)),                     'two-dimensional'),
    (np.array([['a', 'b']] * J, dtype=object), 'must hold numbers'),
    (np.zeros((0, 2)),                       'no rows'),
])
def test_malformed_shapes_are_refused_with_the_fix_named(bad, fragment):
    with pytest.raises(SPM1DError) as e:
        spm1d.stats.glm(_y(), bad, C)
    assert fragment in str(e.value)


def test_no_columns_is_refused():
    with pytest.raises(SPM1DError, match='no columns'):
        spm1d.stats.glm(_y(), np.zeros((J, 0)), np.zeros(0))


@pytest.mark.parametrize('value', [np.nan, np.inf, -np.inf])
def test_non_finite_X_is_refused_and_located(value):
    X = _X()
    X[2, 0] = value
    with pytest.raises(SPM1DError) as e:
        spm1d.stats.glm(_y(), X, C)
    msg = str(e.value)
    assert 'non-finite' in msg
    assert 'row 2, column 0' in msg, 'the message must locate the value'


@pytest.mark.parametrize('value', [np.nan, np.inf])
def test_non_finite_y_is_refused(value):
    y = _y()
    y[3] = value
    with pytest.raises(SPM1DError, match='non-finite'):
        spm1d.stats.ttest(y)


def test_a_rank_deficient_design_is_still_allowed():
    import rft1d
    np.random.seed(0)
    nsubj, nA, nB = 8, 2, 3
    A = np.tile( np.repeat(np.arange(nA), nB), nsubj )
    B = np.tile( np.arange(nB), nA * nsubj )
    S = np.repeat( np.arange(nsubj), nA * nB )
    y = rft1d.randn1d(S.size, 101, 20.0, pad=True)
    out = spm1d.stats.anova2rm(y, A, B, S)
    assert len(out) == 3
    for f in out:
        assert np.all( np.isfinite(f.z) )


def test_the_check_runs_at_construction_not_at_fit():
    from spm1d.stats._glm.design.designs import GLM
    with pytest.raises(SPM1DError):
        GLM( np.arange(J, dtype=float), C )       # no y anywhere in sight
