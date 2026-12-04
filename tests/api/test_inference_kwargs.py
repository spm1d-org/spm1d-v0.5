'''
Inference keyword arguments.
'''

import numpy as np
import pytest
import spm1d
from spm1d.exceptions import SPM1DKeywordError


@pytest.fixture(scope='module')
def t():
    np.random.seed(0)
    return spm1d.stats.ttest( np.random.randn(10, 41) )     # 2**10 = 1024 sign flips, 512 unique for two-tailed inference


def test_default_nperm_is_all_unique_permutations_when_few(t):
    ti = t.inference(0.05, method='perm')
    assert ti._iresults.nuperm == 512
    assert ti._iresults.nperm  == 512
    t0 = spm1d.stats.ttest( np.random.randn(10) )
    assert t0.inference(0.05, method='perm')._iresults.nperm == 512


def test_default_nperm_is_10000_when_many():
    np.random.seed(1)
    ti = spm1d.stats.ttest( np.random.randn(20, 41) ).inference(0.05, method='perm')
    assert ti._iresults.nuperm == 2**19
    assert ti._iresults.nperm  == 10000


def test_specified_nperm_above_total_is_refused(t):
    with pytest.raises(ValueError, match='exceeds the total number'):
        t.inference(0.05, method='perm', nperm=5000)
    assert t.inference(0.05, method='perm', nperm=500)._iresults.nperm == 500
    assert t.inference(0.05, method='perm', nperm=-1)._iresults.nperm == 512


def test_alpha_below_the_smallest_achievable_p(t):
    with pytest.raises(ValueError, match='smallest achievable'):
        t.inference(0.0005, method='perm')


@pytest.mark.parametrize('method,kwargs,belongs_to', [
    ('fdr',    dict(nperm=1000),         'perm'),
    ('rft',    dict(cluster_metric='x'), 'perm'),
    ('perm',   dict(withBonf=True),      'rft'),
    ('bonf',   dict(withBonf=False),     'rft'),
    ('uncorr', dict(approach='bh'),      'fdr'),
])
def test_keyword_of_another_method(t, method, kwargs, belongs_to):
    with pytest.raises(SPM1DKeywordError, match=f'applies to method="{belongs_to}"'):
        t.inference(0.05, method=method, **kwargs)


@pytest.mark.parametrize('method', ['rft', 'perm', 'fdr', 'bonf', 'uncorr'])
def test_unknown_keyword(t, method):
    with pytest.raises(SPM1DKeywordError, match='Unknown keyword argument "foo"'):
        t.inference(0.05, method=method, foo=1)


def test_0d_unsupported_keyword_is_the_same_error():
    t0 = spm1d.stats.ttest( np.random.randn(10) )
    with pytest.raises(SPM1DKeywordError):
        t0.inference(0.05, method='param', nperm=100)
    with pytest.raises(SPM1DKeywordError):
        t0.inference(0.05, method='perm', withBonf=True)


def test_accepted_keywords_still_work(t):
    t.inference(0.05, method='rft', circular=True, withBonf=False)
    t.inference(0.05, method='perm', nperm=200, circular=True, cluster_metric='MaxClusterExtent')
    t.inference(0.05, method='fdr', approach='bh')


def test_plot_p_values_with_no_cluster_p(t):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    np.random.seed(2)
    y  = np.random.randn(10, 41);  y[:, 15:25] += 2.0
    tt = spm1d.stats.ttest( y )
    for method in ('fdr', 'bonf', 'uncorr'):
        ti = tt.inference(0.05, method=method)
        assert ti.h0reject
        ax = plt.axes()
        ti.plot(ax=ax)
        assert ti.plot_p_values(ax=ax) == []
        plt.close('all')
    ti = tt.inference(0.05, method='rft')
    ax = plt.axes()
    ti.plot(ax=ax)
    assert len( ti.plot_p_values(ax=ax) ) == len( ti.clusters )
    plt.close('all')
