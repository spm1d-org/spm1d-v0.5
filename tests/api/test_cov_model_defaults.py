'''
Default cov_model for each procedure.
'''

import warnings
import numpy as np
import pytest

import spm1d
from spm1d.exceptions import SPM1DUserWarning


def _labels(k, nsubj):
    A = np.array(sum([[i] * nsubj for i in range(k)], []))
    S = np.array(list(range(nsubj)) * k)
    return A, S


def _zdf(spm):
    spm = spm[0] if hasattr(spm, '__iter__') else spm
    return float(np.ravel(spm.z)[0]), tuple(float(v) for v in np.ravel(spm.df))


@pytest.mark.parametrize('k,nsubj', [(2, 9), (3, 9), (4, 8), (5, 6)])
def test_anova1rm_defaults_to_unstructured(k, nsubj):
    A, S = _labels(k, nsubj)
    y    = np.random.default_rng(0).standard_normal( A.size )
    with warnings.catch_warnings():
        warnings.simplefilter( 'ignore', SPM1DUserWarning )
        assert _zdf( spm1d.stats.anova1rm(y, A, S) ) \
            == _zdf( spm1d.stats.anova1rm(y, A, S, cov_model='unstructured') )


@pytest.mark.parametrize('k,nsubj', [(3, 9), (4, 8)])
def test_iid_gives_the_exact_integer_df(k, nsubj):
    A, S  = _labels(k, nsubj)
    y     = np.random.default_rng(0).standard_normal( A.size )
    _, df = _zdf( spm1d.stats.anova1rm(y, A, S, cov_model='iid') )
    assert df == (k - 1, (k - 1) * (nsubj - 1))


@pytest.mark.parametrize('k,nsubj', [(3, 9), (4, 8)])
def test_the_default_corrects_the_df_and_not_F(k, nsubj):
    A, S = _labels(k, nsubj)
    y    = np.random.default_rng(0).standard_normal( A.size )
    z0, df0 = _zdf( spm1d.stats.anova1rm(y, A, S, cov_model='iid') )
    z1, df1 = _zdf( spm1d.stats.anova1rm(y, A, S) )
    assert df1 != df0, 'the correction changed nothing'
    assert df1[0] < df0[0], 'the correction should reduce the numerator df'
    assert z1 == pytest.approx(z0), 'the correction adjusts df, not F'


def test_formula_default_matches_the_named_procedure():
    A, S = _labels(3, 9)
    y    = np.random.default_rng(1).standard_normal( A.size )
    a    = _zdf( spm1d.stats.anova1rm(y, A, S) )
    b    = _zdf( spm1d.stats.formula( 'y ~ C(a)', dict(y=y, a=A, s=S), subject='s') )
    assert a[1] == pytest.approx( b[1] )


def test_anova1rm_at_two_levels_matches_the_paired_ttest():
    n    = 10
    A, S = _labels(2, n)
    for seed in range(5):
        y    = np.random.default_rng(seed).standard_normal( A.size )
        with pytest.warns( SPM1DUserWarning, match='ttest_paired' ):
            F, _ = _zdf( spm1d.stats.anova1rm(y, A, S) )
        t, _ = _zdf( spm1d.stats.ttest_paired(y[:n], y[n:]) )
        assert F == pytest.approx(t ** 2)
