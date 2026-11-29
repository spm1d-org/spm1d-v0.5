'''
Null results can be reported.
'''

import numpy as np
import pytest

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import spm1d
from spm1d.prob import fdr


def _null_field(J=10, Q=101):
    '''Smooth curves of alternating sign:  mean ~ 0 everywhere, max|t| < 1.'''
    q = np.linspace(0, 1, Q)
    return np.array([((-1)**i) * np.sin(2*np.pi*q + 0.3*i) for i in range(J)])


def _signal_field(J=12, Q=101, seed=0):
    import rft1d
    np.random.seed(seed)
    y = rft1d.randn1d(J, Q, 20.0, pad=True)
    y[:, 35:65] += 1.6
    return y


def test_fdr_returns_an_infinite_threshold_when_bh_rejects_nothing():
    res = fdr('T', np.full(101, 0.05), (1, 9), alpha=0.05, dirn=0)
    assert res.zc == np.inf
    assert len(res.clusters) == 0


def test_fdr_infinite_threshold_is_positive_for_a_one_sided_lower_test():
    res = fdr('T', np.full(101, 0.05), (1, 9), alpha=0.05, dirn=-1)
    assert res.zc == np.inf
    assert not res.h0reject
    assert len(res.clusters) == 0


def test_fdr_lower_tail_rejects_a_negative_effect():
    z   = -np.full(101, 6.0)
    res = fdr('T', z, (1, 9), alpha=0.05, dirn=-1)
    assert res.zc > 0
    assert res.h0reject
    assert len(res.clusters) == 1
    res = fdr('T', z, (1, 9), alpha=0.05, dirn=1)
    assert not res.h0reject


def test_every_inference_method_handles_a_null_field():
    spm = spm1d.stats.ttest( _null_field() )
    for method in ('rft', 'bonf', 'fdr', 'uncorr'):
        spmi = spm.inference(0.05, method=method)
        assert bool(spmi.h0reject) is False, method   # np.bool_, not bool
        assert spmi.nclusters == 0, method
        assert isinstance(float(spmi.zc), float), method


def test_fdr_still_finds_a_real_effect():
    spmi = spm1d.stats.ttest( _signal_field() ).inference(0.05, method='fdr')
    assert bool(spmi.h0reject) is True
    assert np.isfinite( float(spmi.zc) )
    assert spmi.nclusters >= 1


def test_plot_p_values_with_no_clusters():
    spmi = spm1d.stats.ttest( _null_field() ).inference(0.05)
    assert spmi.nclusters == 0
    fig, ax = plt.subplots()
    try:
        spmi.plot(ax=ax)
        spmi.plot_p_values(ax=ax)
    finally:
        plt.close(fig)


def test_plot_p_values_still_labels_real_clusters():
    spmi = spm1d.stats.ttest( _signal_field() ).inference(0.05)
    assert spmi.nclusters >= 1
    fig, ax = plt.subplots()
    try:
        spmi.plot(ax=ax)
        spmi.plot_p_values(ax=ax)
        assert len(ax.texts) >= spmi.nclusters
    finally:
        plt.close(fig)


@pytest.mark.parametrize('which', ['ttest', 'anova1rm'])
def test_plot_design(which):
    if which == 'ttest':
        spm = spm1d.stats.ttest( _null_field() )
    else:
        g = spm1d.rng.ANOVA1RM(3, nsubj=8, Q=51, fwhm=15, seed=0)
        y, A, S = g.random().astuple()
        spm = spm1d.stats.anova1rm(y, A, S)
    fig, ax = plt.subplots()
    try:
        spm.plot_design(ax=ax)
        assert len(ax.images) == 1
    finally:
        plt.close(fig)


def test_plot_design_0d():
    spm = spm1d.stats.ttest2( np.random.randn(8), np.random.randn(6) )
    fig, ax = plt.subplots()
    try:
        im = spm.plot_design(ax=ax)
        assert len(ax.images) == 1
    finally:
        plt.close(fig)


def test_plot_design_labels_the_terms():
    g = spm1d.rng.ANOVA1RM(3, nsubj=8, Q=51, fwhm=15, seed=0)
    y, A, S = g.random().astuple()
    spm = spm1d.stats.anova1rm(y, A, S)
    fig, ax = plt.subplots()
    try:
        spm.plot_design(ax=ax)
        assert len(ax.texts) == len(spm.design.terms)
    finally:
        plt.close(fig)