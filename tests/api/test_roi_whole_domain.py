
'''
A region covering every node gives the same result as no region.
'''

import numpy as np
import spm1d


def _spm():
    y1, y0 = spm1d.rng.ttest_paired( nsubj=10, Q=101, fwhm=20, seed=5 )
    return spm1d.stats.ttest_paired( y1, y0 )


def test_whole_domain_roi_is_none():
    spm = _spm()
    ti0 = spm.inference( 0.05 )
    ti1 = spm.inference( 0.05, roi=np.array( [True] * 101 ) )
    ti2 = spm.inference( 0.05, roi=np.ones( 101, dtype=int ) )
    for ti in (ti1, ti2):
        assert ti.roi is None
        assert not np.ma.is_masked( ti.z )
        assert 'roi' not in ti._iargs.kwargs
        assert ti == ti0
        assert ti.zc == ti0.zc
        assert ti._sm.resels == ti0._sm.resels


def test_partial_roi_is_kept():
    spm = _spm()
    roi = np.arange( 101 ) >= 50
    ti  = spm.inference( 0.05, roi=roi )
    assert ti.roi is not None
    assert np.array_equal( ti.roi, roi )
    assert np.ma.is_masked( ti.z )
    assert np.array_equal( ti._iargs.kwargs['roi'], roi )
