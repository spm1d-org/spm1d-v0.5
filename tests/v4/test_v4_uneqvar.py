
'''
Tests to ensure that spm1d_v0.4 and spm1d_v0.5 yield the same results
(equal variance NOT assumed, v0.4 datasets)
'''


import pytest
from _util import ignore_deprecation
import spm1d as spm1d_v5
import spm1d_v4




@ignore_deprecation
def test_uneqvar_ttest2_0d():
    d0 = spm1d_v4.data.uv0d.t2.RSFlavor()
    d1 = spm1d_v4.data.uv0d.t2.ColumbiaPlacebo()
    d2 = spm1d_v4.data.uv0d.t2nonspher.RSFlavor()
    d3 = spm1d_v4.data.uv0d.t2nonspher.ColumbiaPlacebo()
    for d in [d0, d1, d2, d3]:
        y0,y1   = d.get_data()
        spm0    = spm1d_v4.stats.ttest2(y0, y1, equal_var=False)
        spm1    = spm1d_v5.stats.ttest2(y0, y1, cov_model='unstructured')
        assert spm1.df == pytest.approx(spm0.df, abs=0.1)





@ignore_deprecation
def test_uneqvar_ttest2_1d():
    d0      = spm1d_v4.data.uv1d.t2.PlantarArchAngle()
    d1      = spm1d_v4.data.uv1d.t2.SimulatedTwoLocalMax()
    for d in [d0, d1]:
        y0,y1   = d.get_data()
        spm0    = spm1d_v4.stats.ttest2(y0, y1, equal_var=False).inference(0.05)
        spm1    = spm1d_v5.stats.ttest2(y0, y1, cov_model='unstructured').inference(0.05)
        assert spm1.df == pytest.approx(spm0.df, abs=0.1)





