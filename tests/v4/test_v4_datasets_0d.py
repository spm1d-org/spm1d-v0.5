'''
Tests to ensure that spm1d_v0.4 and spm1d_v0.5 yield the same results
(0D data, v0.4 datasets)
'''


import pytest
from _util import ignore_deprecation
import spm1d as spm1d_v5
import spm1d_v4
from spm1d.util._v4 import isequal_spm, isequal_ci


@ignore_deprecation
def test_ttest_0d():
    d0      = spm1d_v4.data.uv0d.t1.RSWeightReduction()
    d1      = spm1d_v4.data.uv0d.t1.ColumbiaSalmonella()
    for d in [d0, d1]:
        y,mu    = d.get_data()
        spm0    = spm1d_v4.stats.ttest(y, mu).inference(0.05)
        spm1    = spm1d_v5.stats.ttest(y, mu).inference(0.05)
        assert isequal_spm(spm0, spm1)
        spm0    = spm1d_v4.stats.ttest(y, mu).inference(0.05, two_tailed=True)
        spm1    = spm1d_v5.stats.ttest(y, mu).inference(0.05, dirn=0)
        assert isequal_spm(spm0, spm1)
        spm0    = spm1d_v4.stats.ttest(y, mu).inference(0.05, two_tailed=False)
        spm1    = spm1d_v5.stats.ttest(y, mu).inference(0.05, dirn=1)
        assert isequal_spm(spm0, spm1)
        spm0    = spm1d_v4.stats.ttest(-y, -mu).inference(0.05, two_tailed=False)
        spm0.z *= -1
        spm1    = spm1d_v5.stats.ttest(y, mu).inference(0.05, dirn=-1)
        assert isequal_spm(spm0, spm1)


@ignore_deprecation
def test_ttest_paired_0d():
    d0 = spm1d_v4.data.uv0d.tpaired.RSWeightClinic()
    d1 = spm1d_v4.data.uv0d.tpaired.ColumbiaMileage()
    for d in [d0, d1]:
        y0,y1   = d.get_data()
        spm0    = spm1d_v4.stats.ttest_paired(y0, y1).inference(0.05)
        spm1    = spm1d_v5.stats.ttest_paired(y0, y1).inference(0.05)
        assert isequal_spm(spm0, spm1)
        spm0    = spm1d_v4.stats.ttest_paired(y0, y1).inference(0.05, two_tailed=True)
        spm1    = spm1d_v5.stats.ttest_paired(y0, y1).inference(0.05, dirn=0)
        assert isequal_spm(spm0, spm1)
        spm0    = spm1d_v4.stats.ttest_paired(y0, y1).inference(0.05, two_tailed=False)
        spm1    = spm1d_v5.stats.ttest_paired(y0, y1).inference(0.05, dirn=1)
        assert isequal_spm(spm0, spm1)
        spm0    = spm1d_v4.stats.ttest_paired(y1, y0).inference(0.05, two_tailed=False)
        spm0.z *= -1
        spm1    = spm1d_v5.stats.ttest_paired(y0, y1).inference(0.05, dirn=-1)
        assert isequal_spm(spm0, spm1)


@ignore_deprecation
def test_ttest2_0d():
    d0 = spm1d_v4.data.uv0d.t2.RSFlavor()
    d1 = spm1d_v4.data.uv0d.t2.ColumbiaPlacebo()
    d2 = spm1d_v4.data.uv0d.t2nonspher.RSFlavor()
    d3 = spm1d_v4.data.uv0d.t2nonspher.ColumbiaPlacebo()
    for d in [d0, d1, d2, d3]:
        y0,y1   = d.get_data()
        spm0    = spm1d_v4.stats.ttest2(y0, y1, equal_var=True).inference(0.05)
        spm1    = spm1d_v5.stats.ttest2(y0, y1, cov_model='iid').inference(0.05)
        assert isequal_spm(spm0, spm1)
        spm0    = spm1d_v4.stats.ttest2(y0, y1, equal_var=True).inference(0.05, two_tailed=True)
        spm1    = spm1d_v5.stats.ttest2(y0, y1, cov_model='iid').inference(0.05, dirn=0)
        assert isequal_spm(spm0, spm1)
        spm0    = spm1d_v4.stats.ttest2(y0, y1, equal_var=True).inference(0.05, two_tailed=False)
        spm1    = spm1d_v5.stats.ttest2(y0, y1, cov_model='iid').inference(0.05, dirn=1)
        assert isequal_spm(spm0, spm1)
        spm0    = spm1d_v4.stats.ttest2(y1, y0, equal_var=True).inference(0.05, two_tailed=False)
        spm1    = spm1d_v5.stats.ttest2(y0, y1, cov_model='iid').inference(0.05, dirn=-1)
        spm0.z *= -1


@ignore_deprecation
def test_regress_0d():
    d0 = spm1d_v4.data.uv0d.regress.RSRegression()
    d1 = spm1d_v4.data.uv0d.regress.ColumbiaHeadCircumference()
    for d in [d0, d1]:
        y,x     = d.get_data()
        spm0    = spm1d_v4.stats.regress(y, x).inference(0.05)
        spm1    = spm1d_v5.stats.regress(y, x).inference(0.05)
        assert isequal_spm(spm0, spm1)
        spm0    = spm1d_v4.stats.regress(y,x).inference(0.05, two_tailed=True)
        spm1    = spm1d_v5.stats.regress(y,x).inference(0.05, dirn=0)
        assert isequal_spm(spm0, spm1)
        spm0    = spm1d_v4.stats.regress(y,x).inference(0.05, two_tailed=False)
        spm1    = spm1d_v5.stats.regress(y,x).inference(0.05, dirn=1)
        assert isequal_spm(spm0, spm1)
        spm0    = spm1d_v4.stats.regress(-y,x).inference(0.05, two_tailed=False)
        spm0.z *= -1
        spm1    = spm1d_v5.stats.regress(y,x).inference(0.05, dirn=-1)
        assert isequal_spm(spm0, spm1)


@ignore_deprecation
def test_ci_onesample_0d():
    d0      = spm1d_v4.data.uv0d.ci1.MinnesotaGeyerRate()
    d1      = spm1d_v4.data.uv0d.ci1.WebsterSleep()
    for d in [d0, d1]:
        y,mu    = d.get_data()
        ci4     = spm1d_v4.stats.ci_onesample(y, 0.05, mu)
        ci5     = spm1d_v5.stats.ci_onesample(y, 0.05, mu)
        assert isequal_ci(ci4, ci5)


@ignore_deprecation
def test_ci_pairedsample_0d():
    d0      = spm1d_v4.data.uv0d.cipaired.FraminghamSystolicBloodPressure()
    for d in [d0]:
        y0,y1   = d.get_data()
        ci4     = spm1d_v4.stats.ci_pairedsample(y0, y1, 0.05)
        ci5     = spm1d_v5.stats.ci_pairedsample(y0, y1, 0.05)
        assert isequal_ci(ci4, ci5)


@ignore_deprecation
def test_ci_twosample_0d():
    d0      = spm1d_v4.data.uv0d.ci2.AnimalsInResearch()
    for d in [d0]:
        y0,y1   = d.get_data()
        ci4     = spm1d_v4.stats.ci_twosample(y0, y1, 0.05)
        ci5     = spm1d_v5.stats.ci_twosample(y0, y1, 0.05)
        assert isequal_ci(ci4, ci5)


