'''
Smoke tests for the plotting API.
'''

import pytest


def _drew_the_field(ax, Q):
    """True if a line on ax has Q points."""
    return any( len(ln.get_xdata()) == Q  for ln in ax.lines )


def test_ttest():
    import matplotlib.pyplot as plt
    import spm1d
    import jikudata as jd

    dataset    = jd.Random()
    Y,mu       = dataset.y, dataset.x

    spm        = spm1d.stats.ttest(Y, mu)
    spmi       = spm.inference(0.05, dirn=1)


    fig,AX = plt.subplots( 1, 2, figsize=(8, 3.5) )
    ax     = AX[0]
    plt.sca(ax)
    spm1d.plot.plot_mean_sd(Y)
    ax.axhline(y=0, color='k', linestyle=':')
    ax.set_xlabel('Measurement domain (%)')
    ax.set_ylabel('Dependent Variable')
    ax     = AX[1]
    plt.sca(ax)
    spmi.plot()
    spmi.plot_threshold_label(fontsize=8)
    spmi.plot_p_values(size=6)
    ax.set_xlabel('Measurement domain (%)')
    plt.tight_layout()
    assert len(fig.axes) == 2
    Q = Y.shape[1]
    assert _drew_the_field( fig.axes[0], Q )     # the mean field
    assert _drew_the_field( fig.axes[1], Q )     # the SPM field
    plt.close(fig)
