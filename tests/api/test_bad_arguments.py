'''
Bad arguments raise SPM1D errors.
'''

import numpy as np
import pytest
import rft1d
import spm1d
from spm1d.exceptions import SPM1DError, SPM1DTypeError, SPM1DKeywordError, SPM1DRngError, SPM1DDeprecationWarning

np.random.seed(0)
Q  = 51
y  = rft1d.randn1d(12, Q, 10, pad=True)
y0, y1 = y[:6], y[6:]
A  = np.repeat([0, 1, 2], 4);  B = np.tile([0, 1], 6);  S = np.tile(np.arange(4), 3)
x  = np.random.randn(12)
t1 = spm1d.stats.ttest(y);  t0 = spm1d.stats.ttest(y[:, 0])
f1 = spm1d.stats.anova1(y, A, cov_model='iid')
yy = np.dstack([y, rft1d.randn1d(12, Q, 10, pad=True)])


INFERENCE_1D = [
    dict(alpha=-0.1), dict(alpha=1.5), dict(alpha=0), dict(alpha=1), dict(alpha='0.05'), dict(alpha=None),
    dict(method='RFT'), dict(method=None), dict(method=1),
    dict(dirn=2), dict(dirn='up'), dict(dirn=0.5), dict(dirn=None), dict(dirn=True),
    dict(roi=np.ones(Q + 3, bool)), dict(roi=np.random.randint(0, 3, Q)), dict(roi='left'), dict(roi=np.ones((2, Q), bool)), dict(roi=np.zeros(Q, bool)),
    dict(fwhm=-1), dict(fwhm=0), dict(fwhm='10'), dict(method='perm', fwhm=10),
    dict(method='perm', nperm=0), dict(method='perm', nperm=5), dict(method='perm', nperm='all'), dict(method='perm', nperm=1.5), dict(method='perm', nperm=-2), dict(method='perm', nperm=100.0),
    dict(circular='yes'), dict(circular=1), dict(circular=None), dict(method='perm', nperm=50, cluster_metric='MaxClusterExtnt'),
    dict(withBonf='x'), dict(cluster_size=1), dict(zc=3.0), dict(_zc=-1), dict(_zc='3'), dict(method='fdr', approach='xx'),
    dict(foo=1), dict(two_tailed='yes'), dict(two_tailed=True, dirn=1), dict(method='fdr', nperm=100), dict(method='rft', cluster_metric='x'),
]

@pytest.mark.parametrize('kw', INFERENCE_1D, ids=[str(k) for k in INFERENCE_1D])
def test_1d_inference_bad_arguments(kw):
    kw = dict(kw)
    alpha = kw.pop('alpha', 0.05)
    with pytest.raises(SPM1DError):
        t1.inference(alpha, **kw)


def test_1d_inference_f_statistic_direction():
    for kw in (dict(dirn=0), dict(two_tailed=True), dict(method='perm', nperm=50, dirn=-1)):
        with pytest.raises(SPM1DError):
            f1.inference(0.05, **kw)


INFERENCE_0D = [
    dict(alpha=-0.1), dict(alpha='0.05'), dict(method='rft'), dict(method='prm'), dict(dirn=2), dict(dirn='up'), dict(dirn=True),
    dict(roi=np.ones(3, bool)), dict(fwhm=10), dict(method='perm', nperm=0), dict(method='perm', nperm='all'), dict(method='perm', nperm=1.5),
    dict(circular=True), dict(zc=3.0), dict(_zc=-1), dict(_zc='3'), dict(foo=1), dict(two_tailed='yes'),
]

@pytest.mark.parametrize('kw', INFERENCE_0D, ids=[str(k) for k in INFERENCE_0D])
def test_0d_inference_bad_arguments(kw):
    kw = dict(kw)
    alpha = kw.pop('alpha', 0.05)
    with pytest.raises(SPM1DError):
        t0.inference(alpha, **kw)


def test_error_classes():
    with pytest.raises(SPM1DTypeError):
        t1.inference(0.05, circular='yes')
    with pytest.raises(SPM1DKeywordError):
        t1.inference(0.05, method='fdr', nperm=100)
    with pytest.raises(SPM1DKeywordError):
        spm1d.stats.ttest(y, foo=1)
    with pytest.raises(SPM1DTypeError):
        spm1d.stats.ttest(y, mu='0')
    assert issubclass(SPM1DTypeError, TypeError) and issubclass(SPM1DError, ValueError)


def test_deprecated_names_still_translate_in_1d():
    spm1d.settings.reset_warnings()
    with pytest.warns(SPM1DDeprecationWarning):
        a = t1.inference(0.05, method='perm', iterations=50)
    assert a._iresults.nperm == 50
    with pytest.warns(SPM1DDeprecationWarning):
        b = t1.inference(0.05, two_tailed=False)
    assert b.dirn == 1


PROCEDURES = [
    lambda: spm1d.stats.ttest(y, mu=np.zeros(Q + 1)),
    lambda: spm1d.stats.ttest(y, mu='0'),
    lambda: spm1d.stats.ttest(y, foo=1),
    lambda: spm1d.stats.ttest2(y0, y1[:, 0]),
    lambda: spm1d.stats.ttest2(y0, y1, cov_model=1),
    lambda: spm1d.stats.ttest2(y0, y1, cov_model='unstructred'),
    lambda: spm1d.stats.ttest2(y0, y1, equal_var='yes'),
    lambda: spm1d.stats.ttest2(y0, y1, equal_var=False, cov_model='iid'),
    lambda: spm1d.stats.anova1(y, A, cov_model='iiid'),
    lambda: spm1d.stats.anova1(y, A, foo=1),
    lambda: spm1d.stats.anova2(y, A),
    lambda: spm1d.stats.hotellings2(yy[:6], yy[6:, :, :1]),
    lambda: spm1d.stats.glm(y, np.c_[np.ones(12), x], 'c'),
    lambda: spm1d.stats.formula( 'y ~ 1 + xx', dict(y=y, x=x)),
    lambda: spm1d.stats.formula( 'y ~ 1 + x'),
    lambda: f1.inference(0.05).posthoc(alpha=2),
    lambda: t1.effect_size(foo=1),
    lambda: spm1d.stats.ci_onesample(y, alpha=2),
    lambda: spm1d.stats.anova2(y, A, B, cov_model='iid').inference(0.05, method='xx'),
    lambda: spm1d.stats.anova2(y, A, B, cov_model='iid').inference(0.05, method='perm', nperm='all'),
    lambda: t1.plot(ax='x'),
    lambda: spm1d.io.save('/tmp/_spm1d_bad.h5', 'notanspm'),
]

@pytest.mark.parametrize('i', range(len(PROCEDURES)))
def test_procedure_bad_arguments(i):
    with pytest.raises(SPM1DError):
        PROCEDURES[i]()


def test_rng_bad_arguments():
    for fn in (lambda: spm1d.rng.ttest(nsubj=1, Q=Q, fwhm=10),
               lambda: spm1d.rng.anova2(nlevels=(1, 2)),
               lambda: spm1d.rng.ttest(nsubj=8, Q=Q, fwhm=10, foo=1)):
        with pytest.raises(SPM1DRngError):
            fn()


def test_good_arguments_still_accepted():
    t1.inference(0.05, roi=[True] * Q)
    t1.inference(0.05, roi=(np.arange(Q) < 20).astype(float))
    t1.inference(0.05, 'rft')
    t1.inference(np.float64(0.05), method='perm', nperm=np.int64(50))
    t1.inference(0.05, method='rft', circular=True, withBonf=False)
    spm1d.stats.ttest(y.tolist())
    spm1d.stats.ttest(y, mu=np.zeros(Q))
