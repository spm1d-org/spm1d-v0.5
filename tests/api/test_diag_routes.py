'''
Assumption tests are reachable from every result type.
'''

import numpy as np
import pytest
import spm1d
from spm1d.exceptions import SPM1DError, SPM1DNotImplementedError
from spm1d.stats._diag import spher, eqvar


def _mixed(nsubj=8, seed=0, Q=None):
    rng = np.random.default_rng(seed)
    G   = np.repeat([0, 1], 3 * nsubj)
    B   = np.tile([0, 1, 2], 2 * nsubj)
    S   = np.repeat(np.arange(2 * nsubj), 3)
    y   = rng.normal(size=S.size if Q is None else (S.size, Q))
    return y, G, B, S


def test_formula_rm_result_keys_effects_by_variable_name():
    y, G, B, S = _mixed()
    data = dict(y=y, grp=G, cond=B, subj=S)
    FF   = spm1d.stats.formula('y ~ grp * cond', data, subject='subj')
    r    = FF.test_sphericity()
    assert r.effects == ['cond'] and r['cond'].effect == 'cond'
    assert np.isclose( r['cond'].z, spher._test_effects(y, [B], ['cond'], S, [G])['cond'].z )
    assert np.isclose( FF.test_eqvar().z, eqvar._boxm_mixed(y, (G,), (B,), S).z )
    assert np.isfinite( FF.test_normality().z )


def test_formula_fixed_effects_result_runs_bartlett_over_the_cells_with_covariates_partialled():
    y, G, B, S = _mixed(seed=1)
    x    = np.random.default_rng(11).normal(size=y.size)   # a seed of its own:  seed 1 would reproduce y
    data = dict(y=y, grp=G, cond=B, x=x)
    r    = spm1d.stats.formula('y ~ grp * cond + x', data).test_eqvar()
    assert r.df == (1, 5)
    assert np.isclose( r.z, eqvar._bartlett_cells(y, (G, B), x).z )
    r0   = spm1d.stats.formula('y ~ grp * cond', dict(y=y, grp=G, cond=B)).test_eqvar()
    assert np.isclose( r0.z, eqvar._bartlett_cells(y, (G, B)).z )
    with pytest.raises(SPM1DError, match='no between-subject groups'):
        spm1d.stats.formula('y ~ x', dict(y=y, x=x)).test_eqvar()
    with pytest.raises(SPM1DError, match='not a repeated-measures design'):
        spm1d.stats.formula('y ~ grp * cond', dict(y=y, grp=G, cond=B)).test_sphericity()


@pytest.mark.parametrize('Q', [None, 31])
def test_mixed_designs_are_reachable_through_the_method(Q):
    y, G, B, S = _mixed(Q=Q, seed=2)
    r = spm1d.stats.anova2onerm(y, G, B, S).test_sphericity()
    assert r.effects == ['B']
    assert np.allclose( r['B'].z, spher._test_effects(y, [B], ['B'], S, [G])['B'].z )
    y3 = np.random.default_rng(3).normal(size=(S.size * 2,) if Q is None else (S.size * 2, Q))
    G3, B3, S3 = np.repeat(G, 2), np.repeat(B, 2), np.repeat(S, 2)
    C3 = np.tile([0, 1], S.size)
    r3 = spm1d.stats.anova3tworm(y3, G3, B3, C3, S3).test_sphericity()
    assert r3.effects == ['B', 'B:C']                   # C has two levels:  its main effect has one contrast and is omitted
    assert np.allclose( spm1d.stats.anova3tworm(y3, G3, B3, C3, S3).test_eqvar().z,
                        eqvar._boxm_mixed(y3, (G3,), (B3, C3), S3).z )


def test_saturated_designs_run_all_three_tests():
    rng = np.random.default_rng(4)
    A, B, S = np.tile([0, 0, 0, 1, 1, 1], 8), np.tile([0, 1, 2], 16), np.repeat(np.arange(8), 6)
    y  = rng.normal(size=A.size)
    FF = spm1d.stats.anova2rm(y, A, B, S)
    assert FF.design.issaturated
    assert FF.test_sphericity().effects == ['B', 'A:B']
    assert np.isfinite( FF.test_normality().z )
    with pytest.raises(SPM1DError, match='no between-subject groups'):
        FF.test_eqvar()


def test_0d_results_use_the_0d_test():
    rng = np.random.default_rng(5)
    y, A, S = rng.normal(size=30), np.repeat([0, 1, 2], 10), np.tile(np.arange(10), 3)
    r = spm1d.stats.anova1rm(y, A, S).test_sphericity()
    assert type(r).__name__ == 'SphericityResults0D' and np.ndim(r.z) == 0
    e = spm1d.stats.anova1(y, A).test_eqvar()
    assert type(e).__name__ == 'EqVarResults0D' and np.ndim(e.z) == 0
    t = spm1d.stats.ttest2(y[:15], y[15:]).test_eqvar()
    assert np.isclose( t.z, eqvar._bartlett_cells(y, (np.repeat([0, 1], 15),)).z )


def test_refusals_name_the_design():
    rng = np.random.default_rng(6)
    y, A = rng.normal(size=(30, 3)), np.repeat([0, 1, 2], 10)
    with pytest.raises(SPM1DNotImplementedError, match='not implemented for "manova1"'):
        spm1d.stats.manova1(y, A).test_eqvar()
    with pytest.raises(SPM1DError, match='"manova1" is not a repeated-measures design'):
        spm1d.stats.manova1(y, A).test_sphericity()
    n = spm1d.stats.ttest(y[:, 0]).test_normality()
    with pytest.raises(SPM1DError, match='no fitted data'):
        n.test_eqvar()


def test_too_few_observations_is_an_spm1d_error():
    with pytest.raises(SPM1DError, match='at least 8 observations. Only 6 found'):
        spm1d.stats.ttest( np.random.default_rng(7).normal(size=6) ).test_normality()


def test_an_exact_fit_is_refused_before_the_covariance_is_estimated():
    y, G, B, S = _mixed(seed=1)
    data = dict(y=y, grp=G, cond=B, x=y.copy())        # the covariate is the response:  zero residuals
    with pytest.raises(SPM1DError, match='fits the data exactly'):
        spm1d.stats.formula('y ~ grp * cond + x', data)
