'''
get_estimated_contrast_and_se.
'''

import os, tempfile
import numpy as np
import pytest
from scipy import stats
import rft1d
import spm1d
from spm1d.exceptions import SPM1DError


def _groups(seed=0):
    np.random.seed(seed)
    yA = rft1d.randn1d(10, 101, 20.0, pad=True) + 0.5
    yB = rft1d.randn1d(12, 101, 20.0, pad=True) * 1.5
    return yA, yB


def test_two_sample_pooled():
    yA, yB = _groups()
    cb, se = spm1d.stats.ttest2(yA, yB, cov_model='iid').get_estimated_contrast_and_se()
    sp2 = (yA.var(0, ddof=1) * 9 + yB.var(0, ddof=1) * 11) / 20
    assert np.allclose(cb, yA.mean(0) - yB.mean(0))
    assert np.allclose(se, np.sqrt(sp2 * (1 / 10 + 1 / 12)))


def test_two_sample_welch_identity():
    yA, yB = _groups()
    spm    = spm1d.stats.ttest2(yA, yB, cov_model='unstructured')
    cb, se = spm.get_estimated_contrast_and_se()
    assert np.allclose(cb, yA.mean(0) - yB.mean(0))
    assert np.allclose(spm.z, cb / se)


def test_one_sample_and_paired():
    yA, yB = _groups()
    yB     = yB[:10]
    cb, se = spm1d.stats.ttest(yA, 0.3).get_estimated_contrast_and_se()
    assert np.allclose(cb, yA.mean(0) - 0.3)
    assert np.allclose(se, yA.std(0, ddof=1) / np.sqrt(10))
    cb, se = spm1d.stats.ttest_paired(yA, yB).get_estimated_contrast_and_se()
    d = yA - yB
    assert np.allclose(cb, d.mean(0))
    assert np.allclose(se, d.std(0, ddof=1) / np.sqrt(10))


def test_regression_slope():
    yA, _  = _groups()
    x      = np.linspace(-1, 1, 10)
    cb, se = spm1d.stats.regress(yA, x).get_estimated_contrast_and_se()
    ref    = [stats.linregress(x, yA[:, q]) for q in range(101)]
    assert np.allclose(cb, [r.slope for r in ref])
    assert np.allclose(se, [r.stderr for r in ref])


def test_0d_returns_floats():
    yA, yB = _groups()
    cb, se = spm1d.stats.ttest2(yA[:, 50], yB[:, 50]).get_estimated_contrast_and_se()
    assert isinstance(cb, float) and isinstance(se, float)


def test_post_hoc_identity():
    y, A, S = spm1d.rng.anova1rm(nlevels=3, nsubj=8, Q=101, fwhm=20, seed=1)
    ph      = spm1d.stats.anova1rm(y, A, S, cov_model='iid').inference(0.05).posthoc()
    cb, se  = ph[0].get_estimated_contrast_and_se()
    assert np.allclose(ph[0].z, cb / se, equal_nan=True)


def test_refused_for_f():
    y, A = spm1d.rng.anova1(nlevels=3, nsubj=8, Q=101, fwhm=20, seed=0)
    with pytest.raises(SPM1DError):
        spm1d.stats.anova1(y, A).get_estimated_contrast_and_se()


def test_survives_save_and_load():
    yA, yB = _groups()
    spm    = spm1d.stats.ttest2(yA, yB)
    f      = os.path.join(tempfile.mkdtemp(), 'spm.h5')
    spm1d.io.save(f, spm)
    cb0, se0 = spm.get_estimated_contrast_and_se()
    cb1, se1 = spm1d.io.load(f).get_estimated_contrast_and_se()
    assert np.allclose(cb0, cb1) and np.allclose(se0, se1)
