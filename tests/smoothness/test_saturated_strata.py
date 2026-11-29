'''
Smoothness in saturated repeated-measures designs.
'''

import numpy as np
import pytest
import rft1d
import spm1d


Q = 101


def labels_2rm(nsubj=8):
    '''2x2 fully within-subject labels.'''
    A, B, S = [], [], []
    for i in range(nsubj):
        for ia in range(2):
            for ib in range(2):
                A.append(ia); B.append(ib); S.append(i)
    return [np.asarray(v) for v in (A, B, S)]


def labels_3onerm(ns=4):
    '''2x2 between and 2 within labels.'''
    A, B, C, S = [], [], [], []
    sid = 0
    for ia in range(2):
        for ib in range(2):
            for _ in range(ns):
                for ic in range(2):
                    A.append(ia); B.append(ib); C.append(ic); S.append(sid)
                sid += 1
    return [np.asarray(v) for v in (A, B, C, S)]


def fields(J, fwhm, seed):
    np.random.seed(seed)
    return rft1d.randn1d(J, Q, fwhm, pad=True)


def labels_3rm(nsubj=8):
    """2x2x2 fully within subject."""
    A, B, C, S = [], [], [], []
    for i in range(nsubj):
        for ia in range(2):
            for ib in range(2):
                for ic in range(2):
                    A.append(ia); B.append(ib); C.append(ic); S.append(i)
    return [np.asarray(v) for v in (A, B, C, S)]


def labels_1rm(nsubj=8, nA=3):
    """One-way repeated-measures labels."""
    A, S = [], []
    for i in range(nsubj):
        for ia in range(nA):
            A.append(ia); S.append(i)
    return [np.asarray(v) for v in (A, S)]


def test_issaturated_true_for_the_stratified_designs():
    A, B, S = labels_2rm(8)
    y = fields(A.size, 20.0, 0)
    assert spm1d.stats.anova2rm(y, A, B, S)[0].design.issaturated

    A, B, C, S = labels_3onerm(4)
    y = fields(A.size, 20.0, 0)
    assert spm1d.stats.anova3onerm(y, A, B, C, S)[0].design.issaturated

    A, B, C, S = labels_3rm(8)
    y = fields(A.size, 20.0, 0)
    assert spm1d.stats.anova3rm(y, A, B, C, S)[0].design.issaturated


def test_issaturated_false_for_ordinary_designs():
    y = fields(30, 20.0, 0)
    g = np.array([0]*10 + [1]*10 + [2]*10)
    assert not spm1d.stats.anova1(y, g).design.issaturated
    assert not spm1d.stats.ttest(y).design.issaturated

    A, S = labels_1rm(8, 3)
    y    = fields(A.size, 20.0, 0)
    spm  = spm1d.stats.anova1rm(y, A, S)
    assert not spm.design.issaturated
    assert spm._smoothness_source == 'model residual'


def test_stratum_field_equals_the_two_stage_residual():
    N = 8
    A, B, S = labels_2rm(N)
    y = fields(A.size, 20.0, 1)
    L = spm1d.stats.anova2rm(y, A, B, S)
    d = L[0].design

    Cn = np.eye(N) - np.ones((N, N)) / N
    cvecs = dict(zip(range(3), [np.array([ 1., 1., -1., -1.]),      # Main A
                                np.array([ 1., -1., 1., -1.]),      # Main B
                                np.array([ 1., -1., -1., 1.])]))    # AxB
    T = y.reshape(N, 4, Q)
    for e, c in cvecs.items():
        Pe  = np.outer(c, c) / (c @ c)
        two = np.einsum('mn,nkq->mkq', Cn, T)
        two = np.einsum('nkq,kl->nlq', two, Pe).reshape(N * 4, Q)
        got = d.smoothness_residuals(y, d.contrasts[e])
        assert np.allclose(got, two, atol=1e-10)


def test_strata_sum_to_the_reduced_residual():
    A, B, S = labels_2rm(8)
    y = fields(A.size, 20.0, 2)
    d = spm1d.stats.anova2rm(y, A, B, S)[0].design
    tot = sum(d.smoothness_residuals(y, c) for c in d.contrasts)
    assert np.allclose(tot, d.reduced_residuals(y), atol=1e-10)


def test_reduced_residual_is_a_real_residual():
    A, B, S = labels_2rm(8)
    y = fields(A.size, 20.0, 3)
    spm = spm1d.stats.anova2rm(y, A, B, S)[0]
    assert np.abs(spm.fit.e).max() < 1e-10 * np.abs(y).max()
    assert np.abs(spm.design.reduced_residuals(y)).max() > 0.1 * np.abs(y).max()


@pytest.mark.parametrize('fwhm', [10.0, 20.0, 40.0])
def test_saturated_smoothness_recovers_the_truth(fwhm):
    A, B, S = labels_2rm(8)
    est = []
    for seed in range(20):
        y = fields(A.size, fwhm, seed)
        est.append(spm1d.stats.anova2rm(y, A, B, S)[0].fwhm)
    assert np.mean(est) == pytest.approx(fwhm, rel=0.15)


def test_saturated_spm_reports_its_smoothness_source():
    A, B, S = labels_2rm(8)
    y = fields(A.size, 20.0, 4)
    for spm in spm1d.stats.anova2rm(y, A, B, S):
        assert spm._smoothness_source == 'error stratum'


def test_ordinary_design_still_uses_the_model_residual():
    from spm1d.geom._smoothness import SmoothnessEstimates
    y = fields(30, 20.0, 5)
    g = np.array([0]*10 + [1]*10 + [2]*10)
    spm = spm1d.stats.anova1(y, g)
    assert spm._smoothness_source == 'model residual'
    assert spm.design.smoothness_residuals(y, spm.contrast) is None
    assert spm.fwhm == pytest.approx(
        SmoothnessEstimates(spm.residuals, method='taylor2007').fwhm )


def test_each_effect_gets_its_own_stratum_smoothness():
    A, B, C, S = labels_3onerm(4)
    np.random.seed(7)
    y  = rft1d.randn1d(A.size, Q, 10.0, pad=True)          # within-subject
    u  = np.unique(S)
    y += rft1d.randn1d(u.size, Q, 60.0, pad=True)[np.searchsorted(u, S), :]
    L  = spm1d.stats.anova3onerm(y, A, B, C, S)
    between = L[0].fwhm      # Main A, tested against S
    within  = L[2].fwhm      # Main C, tested against SxC
    assert between > 1.5 * within


def test_normality_test_uses_the_reduced_residual_not_a_stratum():
    A, B, S = labels_2rm(8)
    y   = fields(A.size, 20.0, 6)
    spm = spm1d.stats.anova2rm(y, A, B, S)[0]
    got = spm.test_normality(0.05)
    exp = spm1d.stats._diag.normality.residuals(
              spm.design.reduced_residuals(y) ).inference(0.05)
    assert np.allclose(got.z, exp.z, equal_nan=True)

    strat = spm1d.stats._diag.normality.residuals(
                spm.design.smoothness_residuals(y, spm.contrast) ).inference(0.05)
    assert not np.allclose(got.z, strat.z, equal_nan=True)
