'''
Direction and circularity of the secondary permutation PDF.
'''

import numpy as np
import pytest
import rft1d

import spm1d
from spm1d.prob._perm import metrics as _metrics


@pytest.fixture
def spy(monkeypatch):
    '''Record every (dirn, circular) the secondary PDF asks the metric for.'''
    seen = []
    orig = _metrics.MaxClusterExtent.get_all_cluster_metrics

    def patched(self, z, zc, dirn=1, circular=False):
        seen.append((dirn, circular))
        return orig(self, z, zc, dirn, circular)

    monkeypatch.setattr(_metrics.MaxClusterExtent,
                        'get_all_cluster_metrics', patched)
    return seen


def _t_field(seed=2, n=12, effect=2.0):
    np.random.seed(seed)
    y = rft1d.randn1d(n, 101, 20.0, pad=True)
    y[:, 40:60] += effect            # large enough that the null is rejected
    return y


@pytest.mark.parametrize('dirn', [1, 0, -1])
def test_single_statistic_pdf_uses_the_permuters_direction(spy, dirn):
    y = _t_field() if (dirn >= 0) else -_t_field()
    r = spm1d.stats.ttest(y).inference(0.05, method='perm', nperm=200, dirn=dirn)
    assert r.h0reject                      # otherwise the PDF is never built
    assert spy, 'the secondary PDF was not built'
    assert set(spy) == {(dirn, False)}


def test_multi_contrast_pdf_uses_the_permuters_direction(spy):
    A, B, S = [], [], []
    for i in range(8):
        for ia in range(2):
            for ib in range(2):
                A.append(ia); B.append(ib); S.append(i)
    A, B, S = [np.asarray(v) for v in (A, B, S)]
    np.random.seed(0)
    y = rft1d.randn1d(A.size, 101, 20.0, pad=True)
    y[A == 1, 40:60] += 3.0
    r = spm1d.stats.anova2rm(y, A, B, S).inference(0.05, method='perm', nperm=200)
    assert any(x.h0reject for x in r)
    assert spy, 'the secondary PDFs were not built'
    assert set(spy) == {(1, False)}        # F is one-tailed:  perm() sets dirn 1, as RFT records it


def test_circular_reaches_the_metric(spy):
    y = _t_field()
    spm1d.stats.ttest(y).inference(0.05, method='perm', nperm=200,
                                   dirn=1, circular=True)
    assert spy, 'the secondary PDF was not built'
    assert set(spy) == {(1, True)}
