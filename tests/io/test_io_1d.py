
'''
Test hdf5 writing and reading
'''


import pytest
import spm1d
import spm1d_v4
from _ioutil import _clean_wd, _init_wd, _test_save_load_reexec_1d


    

def test_ttest():
    _init_wd()
    d0 = spm1d_v4.data.uv1d.t1.Random()
    d1 = spm1d_v4.data.uv1d.t1.SimulatedPataky2015a()
    d2 = spm1d_v4.data.uv1d.t1.SimulatedPataky2015b()
    for d in [d0,d1,d2]:
        y,mu      = d.get_data()
        spm       = spm1d.stats.ttest(y, mu)
        _test_save_load_reexec_1d(spm)
    _clean_wd()


def test_ttest_paired():
    _init_wd()
    d0 = spm1d_v4.data.uv1d.t2.PlantarArchAngle()
    for d in [d0]:
        y0,y1     = d.get_data()
        spm       = spm1d.stats.ttest_paired(y1, y0)
        _test_save_load_reexec_1d(spm)
    _clean_wd()


def test_ttest2():
    _init_wd()
    d0 = spm1d_v4.data.uv1d.t2.PlantarArchAngle()
    d1 = spm1d_v4.data.uv1d.t2.SimulatedTwoLocalMax()
    for d in [d0, d1]:
        y0,y1     = d.get_data()
        spm       = spm1d.stats.ttest2(y0, y1, cov_model='iid')
        _test_save_load_reexec_1d(spm)
    _clean_wd()


def test_regress():
    _init_wd()
    d0 = spm1d_v4.data.uv1d.regress.SimulatedPataky2015c()
    d1 = spm1d_v4.data.uv1d.regress.SpeedGRF()
    for d in [d0,d1]:
        y,x       = d.get_data()
        spm       = spm1d.stats.regress(y, x)
        _test_save_load_reexec_1d(spm)
    _clean_wd()

