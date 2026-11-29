'''
Point-level p values with a search region.
'''

import numpy as np
import pytest
import rft1d
import spm1d


def _spm():
    np.random.seed(0)
    y = rft1d.randn1d(10, 101, 20.0, pad=True)
    y[:, 60:90] += 2.0                       # strong effect outside the region
    return spm1d.stats.ttest(y)


@pytest.mark.parametrize('method', ['bonf', 'uncorr', 'fdr'])
def test_p_point_masked_outside_region(method):
    roi = np.arange(101) < 40
    ti  = _spm().inference(0.05, method=method, roi=roi)
    p   = ti._iresults.p_point
    assert np.ma.is_masked(p)
    assert np.ma.getmaskarray(p)[~roi].all()
    assert not np.ma.getmaskarray(p)[roi].any()
    assert np.isclose(ti.p_zmax, np.asarray(p)[roi].min())


def test_p_zmax_ignores_the_effect_outside_the_region():
    roi = np.arange(101) < 40
    spm = _spm()
    for method in ('bonf', 'uncorr'):
        ti  = spm.inference(0.05, method=method, roi=roi)
        pin = spm.inference(0.05, method=method)._iresults.p_point   # whole field, unmasked
        assert ti.p_zmax > np.asarray(pin)[~roi].min()               # the strong effect outside is not reported
    ti = spm.inference(0.05, method='uncorr', roi=roi)
    assert np.isclose(ti.p_zmax, np.asarray(spm.inference(0.05, method='uncorr')._iresults.p_point)[roi].min())


@pytest.mark.parametrize('dirn', [0, 1, -1])
def test_rft_reports_no_point_p_and_p_zmax_is_the_extremes_p(dirn):
    roi = np.arange(101) < 40
    spm = _spm()
    for ti in ( spm.inference(0.05, dirn=dirn), spm.inference(0.05, dirn=dirn, roi=roi) ):
        assert ti._iresults.p_point is None
        nNodes = int( np.ma.count(ti.z) ) if np.ma.is_masked(ti.z) else ti.z.size
        calc   = rft1d.prob.RFTCalculatorResels(STAT='T', df=ti.df, resels=ti.resels, withBonf=True, nNodes=nNodes)
        p      = float( calc.sf( ti.zmax ) )
        p      = min(1.0, 2*p) if (dirn==0) else p
        assert np.isclose(ti.p_zmax, p)
    ti_roi = spm.inference(0.05, dirn=1, roi=roi)
    assert ti_roi.zmax < spm.inference(0.05, dirn=1).zmax      # the effect outside the region is not seen


def test_rft_p_point_computed_on_request_with_one_warning():
    import warnings
    from spm1d.exceptions import SPM1DUserWarning
    from spm1d._settings import settings
    spm = _spm()
    settings._warned.clear()
    for dirn in (1, 0, -1):
        ti = spm.inference(0.05, dirn=dirn)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always')
            p = ti.p_point
        assert ti._iresults.p_point is None
        assert p.shape == (101,) and np.isclose(p.min(), ti.p_zmax)
        kinds = [type(x.message) for x in w if 'p_point' in str(x.message)]
        assert kinds == ([SPM1DUserWarning] if dirn == 1 else [])
    roi = np.arange(101) < 40
    ti  = spm.inference(0.05, dirn=1, roi=roi)
    p   = ti.p_point
    assert np.ma.getmaskarray(p)[~roi].all() and np.isclose(np.asarray(p)[roi].min(), ti.p_zmax)
    tp  = spm.inference(0.05, method='perm', nperm=50)
    assert tp.p_point is tp._iresults.p_point
