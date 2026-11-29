'''
Smoke tests for the plotting API.
'''

import pytest


def _drew_the_field(ax, Q):
    """True if a line on ax has Q points."""
    return any( len(ln.get_xdata()) == Q  for ln in ax.lines )


def test_ttest2():
    import matplotlib.pyplot as plt
    import spm1d
    import jikudata as jd
    
    dataset    = jd.PlantarArchAngle()
    dataset    = jd.SimulatedTwoLocalMax()
    y,x        = dataset.y, dataset.x
    y0,y1      = y[x==0], y[x==1]


    alpha      = 0.05
    t          = spm1d.stats.ttest2(y1, y0, cov_model='iid')
    ti         = t.inference(alpha, dirn=0)
    
    plt.close('all')
    fig,AX = plt.subplots( 1, 2, figsize=(8, 3.5) )
    ax     = AX[0]
    plt.sca(ax)
    spm1d.plot.plot_mean_sd(y0)
    spm1d.plot.plot_mean_sd(y1, linecolor='r', facecolor='r')
    ax.axhline(y=0, color='k', linestyle=':')
    ax.set_xlabel('Time (%)')
    ax.set_ylabel('Plantar arch angle  (deg)')
    ax     = AX[1]
    plt.sca(ax)
    ti.plot()
    ti.plot_threshold_label(fontsize=8)
    ti.plot_p_values(size=10, offset_all_clusters=(0,0.9))
    ax.set_xlabel('Time (%)')
    plt.tight_layout()
    assert len(fig.axes) == 2
    Q = y0.shape[1]
    assert _drew_the_field( fig.axes[0], Q )     # the mean field
    assert _drew_the_field( fig.axes[1], Q )     # the SPM field
    plt.close(fig)
