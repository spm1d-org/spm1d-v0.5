
'''
Tests to ensure that spm1d_v0.4 and spm1d_v0.5 yield the same results
(1D data, random datasets)
'''


import pytest
from _util import ignore_deprecation
import spm1d as spm1d_v5
import spm1d_v4
from spm1d.util._v4 import isequal_spm
import numpy as np
import rft1d




@ignore_deprecation
def test_ttest_1d():
    np.random.seed(1)
    y       = rft1d.randn1d( 8, 101, 20 )
    spm0    = spm1d_v4.stats.ttest(y, 0).inference(0.05)
    spm1    = spm1d_v5.stats.ttest(y, 0).inference(0.05)
    assert isequal_spm(spm0, spm1)


@ignore_deprecation
def test_ttest2_1d():
    np.random.seed(1)
    y0      = rft1d.randn1d( 8, 101, 20 )
    y1      = rft1d.randn1d( 12, 101, 20 )
    spm0    = spm1d_v4.stats.ttest2(y0, y1, equal_var=True).inference(0.05)
    spm1    = spm1d_v5.stats.ttest2(y0, y1, cov_model='iid').inference(0.05)
    assert isequal_spm(spm0, spm1)

@ignore_deprecation
def test_regress_1d():
    np.random.seed(1)
    y       = rft1d.randn1d( 8, 101, 20 )
    x       = np.random.randn( 8 )
    spm0    = spm1d_v4.stats.regress(y, x).inference(0.05)
    spm1    = spm1d_v5.stats.regress(y, x).inference(0.05)
    assert isequal_spm(spm0, spm1)


@ignore_deprecation
def test_glm_1d():
    np.random.seed(3)
    y       = rft1d.randn1d( 16, 101, 20 )
    X       = np.zeros( (16,2) )
    X[:8,0] = 1
    X[8:,1] = 1
    c       = np.array([1,-1])
    spm0    = spm1d_v4.stats.glm(y, X, c).inference(0.05)
    spm1    = spm1d_v5.stats.glm(y, X, c).inference(0.05)
    assert isequal_spm(spm0, spm1)



