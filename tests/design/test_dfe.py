'''
Residual degrees of freedom.
'''

import itertools

import numpy as np
import pytest

import spm1d
from spm1d.exceptions import SPM1DError
from spm1d.stats._glm.design.designs import ANOVA1, ANOVA2, ANOVA3
from spm1d._la import rank


def _balanced(levels, n):
    '''Balanced factor labels, one entry per observation, n per cell.'''
    J, out, inner = n * int(np.prod(levels)), [], n
    for nl in reversed(levels):
        out.insert(0, np.tile(np.repeat(np.arange(nl), inner), J // (nl * inner)))
        inner *= nl
    return out


def _dfes(design):
    '''Error df of every effect.'''
    df0 = design.df0
    df0 = [df0] if isinstance(df0, tuple) else df0
    return [int(dfe) for _, dfe in df0]


def _check(design, ncells, n):
    exact  = int(design.J - rank(design.X))
    closed = ncells * (n - 1)
    assert exact == closed
    assert _dfes(design) == [closed] * len(_dfes(design))


COUNTED_HIGH_2 = [(3,2,2), (4,4,2), (4,4,3), (4,4,4), (4,4,5), (6,6,2), (6,6,3),
                  (7,8,2), (7,9,3), (8,8,3), (9,10,2), (11,11,5), (12,5,2)]
COUNTED_HIGH_3 = [(2,3,2,2), (2,4,4,2), (4,2,4,2), (5,2,5,3)]


@pytest.mark.parametrize('a,b,n', COUNTED_HIGH_2)
def test_anova2_dfe_is_exact_on_the_known_designs(a, b, n):
    _check( ANOVA2( *_balanced((a,b), n) ), a*b, n )


@pytest.mark.parametrize('a,b,c,n', COUNTED_HIGH_3)
def test_anova3_dfe_is_exact_on_the_known_designs(a, b, c, n):
    _check( ANOVA3( *_balanced((a,b,c), n) ), a*b*c, n )


@pytest.mark.filterwarnings('ignore:(?s).*two levels.*:UserWarning')
def test_anova1_dfe_is_exact_over_a_grid():
    for a, n in itertools.product(range(2,9), range(2,9)):
        _check( ANOVA1( *_balanced((a,), n) ), a, n )


def test_anova2_dfe_is_exact_over_a_grid():
    for a, b, n in itertools.product(range(2,7), range(2,7), range(2,6)):
        _check( ANOVA2( *_balanced((a,b), n) ), a*b, n )


def test_anova3_dfe_is_exact_over_a_grid():
    for a, b, c, n in itertools.product(range(2,5), range(2,5), range(2,5), range(2,4)):
        _check( ANOVA3( *_balanced((a,b,c), n) ), a*b*c, n )


@pytest.mark.filterwarnings('ignore:(?s).*two levels.*:UserWarning')
def test_anova1_unreplicated_raises():
    with pytest.raises(SPM1DError):
        spm1d.stats.anova1( np.array([1.0, 2.0]), np.array([0,1]) )


def test_anova2_unreplicated_raises():
    A, B = _balanced((3,4), 1)
    with pytest.raises(SPM1DError):
        spm1d.stats.anova2( np.arange(12, dtype=float), A, B )


def test_anova3_unreplicated_raises():
    A, B, C = _balanced((2,2,2), 1)
    with pytest.raises(SPM1DError):
        spm1d.stats.anova3( np.arange(8, dtype=float), A, B, C )


def test_anova1rm_one_subject_raises():
    with pytest.raises(SPM1DError):
        spm1d.stats.anova1rm( np.arange(3, dtype=float),
                              np.array([0,1,2]), np.array([0,0,0]) )


def test_anova2rm_one_subject_raises():
    with pytest.raises(SPM1DError):
        spm1d.stats.anova2rm( np.arange(4, dtype=float), np.array([0,0,1,1]),
                              np.array([0,1,0,1]), np.array([0,0,0,0]) )


def test_anova2onerm_one_subject_raises():
    with pytest.raises(SPM1DError):
        spm1d.stats.anova2onerm( np.arange(4, dtype=float), np.array([0,0,1,1]),
                                 np.array([0,1,0,1]), np.array([0,0,0,0]) )


def test_replicated_anova2_reports_the_exact_dfe():
    A, B = _balanced((3,4), 2)
    y    = np.random.default_rng(0).normal(size=A.size)
    spms = spm1d.stats.anova2(y, A, B, cov_model='iid')
    assert [int(spm.df[1]) for spm in spms] == [12, 12, 12]


def test_replicated_anova3_reports_the_exact_dfe():
    A, B, C = _balanced((2,3,2), 3)
    y       = np.random.default_rng(1).normal(size=A.size)
    spms    = spm1d.stats.anova3(y, A, B, C, cov_model='iid')
    assert [int(spm.df[1]) for spm in spms] == [24] * 7
