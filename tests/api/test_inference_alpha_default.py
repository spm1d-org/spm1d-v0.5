'''
inference() defaults to alpha = 0.05.
'''

import inspect

import numpy as np
import pytest

import spm1d
from spm1d._results.spm import SPM0D
from spm1d._results.spm import SPM1D
from spm1d._results.lists import SPMList


@pytest.mark.parametrize('cls', [SPM0D, SPM1D, SPMList])
def test_the_signature_carries_the_default(cls):
    p = inspect.signature(cls.inference).parameters['alpha']
    assert p.default == 0.05


def test_0d_bare_call_matches_an_explicit_005():
    rng = np.random.default_rng(0)
    y   = rng.standard_normal(12)
    a   = spm1d.stats.ttest(y, 0).inference()
    b   = spm1d.stats.ttest(y, 0).inference(0.05)
    assert float(a.zc) == pytest.approx(float(b.zc))
    assert a.h0reject == b.h0reject


def test_1d_bare_call_matches_an_explicit_005():
    rft1d = pytest.importorskip('rft1d')
    np.random.seed(0)
    y = rft1d.randn1d(10, 51, 15.0, pad=True)
    a = spm1d.stats.ttest(y, 0).inference()
    b = spm1d.stats.ttest(y, 0).inference(0.05)
    assert float(np.ravel(a.zc)[0]) == pytest.approx(float(np.ravel(b.zc)[0]))
    assert a.h0reject == b.h0reject


def test_a_list_and_its_members_agree_bare():
    rng = np.random.default_rng(1)
    y   = rng.standard_normal(24)
    A   = np.repeat([0, 1], 12)
    B   = np.tile(np.repeat([0, 1], 6), 2)
    spms = spm1d.stats.anova2(y, A, B)
    from_list    = [float(s.zc)  for s in spms.inference()]
    from_members = [float(spm1d.stats.anova2(y, A, B)[i].inference().zc)
                    for i in range(len(spms))]
    assert from_list == pytest.approx(from_members)


def test_alpha_is_still_positional():
    rng = np.random.default_rng(2)
    y   = rng.standard_normal(12)
    a   = spm1d.stats.ttest(y, 0).inference(0.01)
    b   = spm1d.stats.ttest(y, 0).inference(alpha=0.01)
    assert float(a.zc) == pytest.approx(float(b.zc))
    assert float(a.zc) > float(spm1d.stats.ttest(y, 0).inference().zc)
