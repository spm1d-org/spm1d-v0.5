
'''
Test hdf5 writing and reading
'''


import pytest
import spm1d
import spm1d_v4
from _ioutil import _clean_wd, _init_wd, _test_save_load_reexec_0d


    

def test_ttest():
    _init_wd()
    d0      = spm1d_v4.data.uv0d.t1.RSWeightReduction()
    d1      = spm1d_v4.data.uv0d.t1.ColumbiaSalmonella()
    for d in [d0, d1]:
        y,mu      = d.get_data()
        spm       = spm1d.stats.ttest(y, mu)
        _test_save_load_reexec_0d(spm)
    _clean_wd()


def test_ttest_paired():
    _init_wd()
    d0 = spm1d_v4.data.uv0d.tpaired.RSWeightClinic()
    d1 = spm1d_v4.data.uv0d.tpaired.ColumbiaMileage()
    for d in [d0, d1]:
        y0,y1     = d.get_data()
        spm       = spm1d.stats.ttest_paired(y1, y0)
        _test_save_load_reexec_0d(spm)
    _clean_wd()


def test_ttest2():
    _init_wd()
    d0 = spm1d_v4.data.uv0d.t2.RSFlavor()
    d1 = spm1d_v4.data.uv0d.t2.ColumbiaPlacebo()
    d2 = spm1d_v4.data.uv0d.t2nonspher.RSFlavor()
    d3 = spm1d_v4.data.uv0d.t2nonspher.ColumbiaPlacebo()
    for d in [d0, d1, d2, d3]:
        y0,y1     = d.get_data()
        spm       = spm1d.stats.ttest2(y0, y1, cov_model='iid')
        _test_save_load_reexec_0d(spm)
    _clean_wd()


def test_regress():
    _init_wd()
    d0 = spm1d_v4.data.uv0d.regress.RSRegression()
    d1 = spm1d_v4.data.uv0d.regress.ColumbiaHeadCircumference()
    for d in [d0, d1]:
        y,x       = d.get_data()
        spm       = spm1d.stats.regress(y, x)
        _test_save_load_reexec_0d(spm)
    _clean_wd()

