'''
Flat and very smooth data.
'''

import numpy as np
import pytest
import scipy.stats
import spm1d
from spm1d.exceptions import SPM1DInfiniteSmoothnessError


def _flat(J=5, Q=101, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(J, 1)) * np.ones((J, Q))


def test_flat_lines_are_refused():
    y0, y1 = _flat(seed=0), _flat(seed=1)
    with pytest.raises(SPM1DInfiniteSmoothnessError, match='0D'):
        spm1d.stats.ttest2(y1, y0)
    with pytest.raises(SPM1DInfiniteSmoothnessError):
        spm1d.stats.ttest(y0)
    with pytest.raises(SPM1DInfiniteSmoothnessError):
        spm1d.stats.ttest2(y1, y0, _fwhm_method='spm1d-v04')
    spm1d.stats.ttest2(y1[:, 0], y0[:, 0]).inference(0.05)      # the 0D form works


def test_flat_lines_with_rounding_noise_are_refused():
    from spm1d.geom._smoothness import SmoothnessEstimates
    rng = np.random.default_rng(0)
    e   = _flat(J=10, seed=2)
    e   = e - e.mean(axis=0)
    m   = rng.random(e.shape) < 0.3
    e[m] = np.nextafter(e[m], np.inf)
    assert np.abs(np.diff(e, axis=1)).max() > 0
    for method in ('taylor2007', 'barnes2013', 'spm1d-v04'):
        with pytest.raises(SPM1DInfiniteSmoothnessError, match='0D'):
            SmoothnessEstimates(e, method=method)
    with pytest.raises(SPM1DInfiniteSmoothnessError):
        SmoothnessEstimates(np.dstack([e, e]), method='taylor2008')


def test_flat_region_is_refused_at_inference():
    rng = np.random.default_rng(0)
    y   = rng.normal(size=(8, 101))
    y[:, :50] = y[:, [0]]                      # flat over the first half only
    t   = spm1d.stats.ttest(y)                 # whole field: finite smoothness
    assert np.isfinite(t.fwhm)
    t.inference(0.05)
    with pytest.raises(SPM1DInfiniteSmoothnessError, match='at nodes 0 to 49'):
        t.inference(0.05, roi=np.arange(101) < 50)


@pytest.mark.parametrize('period', [1e3, 1e6, 1e12])
def test_very_smooth_fields_are_finite_and_converge(period):
    J, Q = 10, 101
    rng  = np.random.default_rng(int(period) % 1000)
    q    = np.arange(Q)
    y    = rng.normal(size=(J, 1)) + rng.normal(size=(J, 1)) * np.sin(2*np.pi*q/period + rng.uniform(0, 2*np.pi, size=(J, 1)))
    t    = spm1d.stats.ttest(y)
    ti   = t.inference(0.05, dirn=0)
    assert np.isfinite([t.fwhm, t.lkc, t.resels[1], ti.zc, ti.p_zmax]).all()
    t0d  = scipy.stats.t.isf(0.025, J - 1)
    assert ti.zc >= t0d - 1e-6
    if period >= 1e6:
        assert abs(ti.zc - t0d) < 1e-6
