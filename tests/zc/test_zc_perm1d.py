'''
Verify whether the nonparametric "perm" inference yields a critical threshold
zc close to the parametric threshold (for 1D data)

The purpose is not to generate an accurate permutation density, but instead to
see whether a rough density can approximate the parametric zc
'''

import numpy as np
import spm1d
from _zcutil import assert_zc_close

import spm1d_v4


DIM = 1


def test_ttest():
    d0     = spm1d_v4.data.uv1d.t1.Random()
    d1     = spm1d_v4.data.uv1d.t1.SimulatedPataky2015a()
    d2     = spm1d_v4.data.uv1d.t1.SimulatedPataky2015b()

    params = [(11, -1, 0.20),
              (12, -1, 0.03),
              (13, -1, 0.02)]
    for d,(seed,nperm,rtol) in zip([d0, d1, d2], params):
        np.random.seed(seed)
        y,mu    = d.get_data()
        _spm    = spm1d.stats.ttest(y, mu)
        spm     = _spm.inference(0.05, method='rft', dirn=1)
        snpm    = _spm.inference(0.05, method='perm', dirn=1, nperm=nperm)
        assert_zc_close(_spm, spm, snpm, nperm, DIM, rtol)


def test_ttest_paired():
    d0     = spm1d_v4.data.uv1d.t2.PlantarArchAngle()
    params = [(14, -1, 0.13)]
    for d,(seed,nperm,rtol) in zip([d0], params):
        np.random.seed(seed)
        y0,y1   = d.get_data()
        _spm    = spm1d.stats.ttest_paired(y1, y0)
        spm     = _spm.inference(0.05, method='rft', dirn=1)
        snpm    = _spm.inference(0.05, method='perm', dirn=1, nperm=nperm)
        assert_zc_close(_spm, spm, snpm, nperm, DIM, rtol)


def test_ttest2():
    d0     = spm1d_v4.data.uv1d.t2.PlantarArchAngle()
    d1     = spm1d_v4.data.uv1d.t2.SimulatedTwoLocalMax()
    params = [(5,  1000, 0.06),
              (15,   -1, 0.04)]
    for d,(seed,nperm,rtol) in zip([d0, d1], params):
        np.random.seed(seed)
        y0,y1   = d.get_data()
        _spm    = spm1d.stats.ttest2(y1, y0, cov_model='iid')
        spm     = _spm.inference(0.05, method='rft', dirn=1)
        snpm    = _spm.inference(0.05, method='perm', dirn=1, nperm=nperm)
        assert_zc_close(_spm, spm, snpm, nperm, DIM, rtol)


def test_regress():
    d0     = spm1d_v4.data.uv1d.regress.SimulatedPataky2015c()
    d1     = spm1d_v4.data.uv1d.regress.SpeedGRF()
    params = [(0,   1000, 0.03),
              (105, 1000, 0.14)]
    for d,(seed,nperm,rtol) in zip([d0, d1], params):
        np.random.seed(seed)
        y,x     = d.get_data()
        _spm    = spm1d.stats.regress(y, x)
        spm     = _spm.inference(0.05, method='rft', dirn=1)
        snpm    = _spm.inference(0.05, method='perm', dirn=1, nperm=nperm)
        assert_zc_close(_spm, spm, snpm, nperm, DIM, rtol)
