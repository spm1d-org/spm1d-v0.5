
'''
Tests to ensure that spm1d can reproduce corrected degrees of freedom (df)
for the case of unequal variance
'''

import pytest
import spm1d
import spm1d_v4





def test_ttest2():
    d0     = spm1d_v4.data.uv0d.t2nonspher.RSFlavor()
    d1     = spm1d_v4.data.uv0d.t2nonspher.ColumbiaPlacebo()
    tol    = 0.01
    for d in [d0, d1]:
        y0,y1   = d.get_data()
        spm     = spm1d.stats.ttest2(y1, y0, cov_model='unstructured')
        assert spm.df == pytest.approx(d.df, abs=tol)


