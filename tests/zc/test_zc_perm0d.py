'''
Verify whether the nonparametric "perm" inference yields a critical threshold
zc close to the parametric threshold (for 0D data)

The purpose is not to generate an accurate permutation density, but instead to
see whether a rough density can approximate the parametric zc
'''

import numpy as np
import spm1d
from _zcutil import assert_zc_close

import spm1d_v4


DIM = 0


def test_ttest():
    d0     = spm1d_v4.data.uv0d.t1.RSWeightReduction()
    d1     = spm1d_v4.data.uv0d.t1.ColumbiaSalmonella()

    params = [(4, -1, 0.02),
              (5, -1, 0.02)]
    for d,(seed,nperm,rtol) in zip([d0, d1], params):
        np.random.seed(seed)
        y,mu    = d.get_data()
        _spm    = spm1d.stats.ttest(y, mu)
        spm     = _spm.inference(0.05, method='param', dirn=1)
        snpm    = _spm.inference(0.05, method='perm', dirn=1, nperm=nperm)
        assert_zc_close(_spm, spm, snpm, nperm, DIM, rtol)


def test_ttest_paired():
    d0     = spm1d_v4.data.uv0d.tpaired.RSWeightClinic()
    d1     = spm1d_v4.data.uv0d.tpaired.ColumbiaMileage()
    params = [(4, -1, 0.01),
              (7, -1, 0.09)]
    for d,(seed,nperm,rtol) in zip([d0, d1], params):
        np.random.seed(seed)
        y0,y1   = d.get_data()
        _spm    = spm1d.stats.ttest_paired(y1, y0)
        spm     = _spm.inference(0.05, method='param', dirn=1)
        snpm    = _spm.inference(0.05, method='perm', dirn=1, nperm=nperm)
        assert_zc_close(_spm, spm, snpm, nperm, DIM, rtol)


def test_ttest2():
    d0     = spm1d_v4.data.uv0d.t2.RSFlavor()
    d1     = spm1d_v4.data.uv0d.t2.ColumbiaPlacebo()
    params = [(0, -1, 0.04),
              (1, -1, 0.05)]
    for d,(seed,nperm,rtol) in zip([d0, d1], params):
        np.random.seed(seed)
        y0,y1   = d.get_data()
        _spm    = spm1d.stats.ttest2(y1, y0, cov_model='iid')
        spm     = _spm.inference(0.05, method='param', dirn=1)
        snpm    = _spm.inference(0.05, method='perm', dirn=1, nperm=nperm)
        assert_zc_close(_spm, spm, snpm, nperm, DIM, rtol)


def test_regress():
    d0     = spm1d_v4.data.uv0d.regress.RSRegression()
    d1     = spm1d_v4.data.uv0d.regress.ColumbiaHeadCircumference()
    params = [(0, 1000, 0.03),
              (2, 1000, 0.06)]
    for d,(seed,nperm,rtol) in zip([d0, d1], params):
        np.random.seed(seed)
        y,x     = d.get_data()
        _spm    = spm1d.stats.regress(y, x)
        spm     = _spm.inference(0.05, method='param', dirn=1)
        snpm    = _spm.inference(0.05, method='perm', dirn=1, nperm=nperm)
        assert_zc_close(_spm, spm, snpm, nperm, DIM, rtol)
