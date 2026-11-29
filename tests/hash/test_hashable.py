
'''
Tests to ensure that outputs from spm1d.stats are hashable
'''



import numpy as np
import spm1d
import rft1d



def test_ttest_0d():
    np.random.seed(0)
    y       = np.random.randn( 8 )
    spm0    = spm1d.stats.ttest(y, 0).inference(0.05)
    spm1    = spm1d.stats.ttest(y, 0).inference(0.05)
    assert spm0 == spm1

def test_ttest_1d():
    np.random.seed(1)
    y       = rft1d.randn1d( 8, 101, 20 )
    spm0    = spm1d.stats.ttest(y, 0).inference(0.05)
    spm1    = spm1d.stats.ttest(y, 0).inference(0.05)
    assert spm0 == spm1




def test_ttest2_0d():
    np.random.seed(0)
    y0      = np.random.randn( 8 )
    y1      = np.random.randn( 12 )
    spm0    = spm1d.stats.ttest2(y0, y1).inference(0.05)
    spm1    = spm1d.stats.ttest2(y0, y1).inference(0.05)
    assert spm0 == spm1

def test_ttest2_1d():
    np.random.seed(1)
    y0      = rft1d.randn1d( 8, 101, 20 )
    y1      = rft1d.randn1d( 12, 101, 20 )
    spm0    = spm1d.stats.ttest2(y0, y1).inference(0.05)
    spm1    = spm1d.stats.ttest2(y0, y1).inference(0.05)
    assert spm0 == spm1




def test_regress_0d():
    np.random.seed(0)
    y       = np.random.randn( 8 )
    x       = np.random.randn( 8 )
    spm0    = spm1d.stats.regress(y, x).inference(0.05)
    spm1    = spm1d.stats.regress(y, x).inference(0.05)
    assert spm0 == spm1

def test_regress_1d():
    np.random.seed(1)
    y       = rft1d.randn1d( 8, 101, 20 )
    x       = np.random.randn( 8 )
    spm0    = spm1d.stats.regress(y, x).inference(0.05)
    spm1    = spm1d.stats.regress(y, x).inference(0.05)
    assert spm0 == spm1





