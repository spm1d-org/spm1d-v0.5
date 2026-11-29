
'''
Smoke tests for the plotting API.
'''

import pytest


def _drew_the_field(ax, Q):
    """True if a line on ax has Q points."""
    return any( len(ln.get_xdata()) == Q  for ln in ax.lines )






def test_regress():
    import matplotlib.pyplot as plt
    import spm1d
    import jikudata as jd

    dataset    = jd.SpeedGRF()
    y,x        = dataset.y, dataset.x
    ti         = spm1d.stats.regress(y, x).inference(0.05, dirn=1)

    plt.close('all')
    fig    = plt.figure()
    ax     = plt.axes()
    ti.plot()
    ti.plot_threshold_label(fontsize=8)
    ti.plot_p_values(size=8)
    ax.set_xlabel('Time (%)')
    plt.tight_layout()
    assert len(fig.axes) == 1
    assert _drew_the_field( fig.axes[0], y.shape[1] )
    plt.close(fig)


