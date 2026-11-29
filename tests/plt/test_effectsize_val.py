'''
Smoke tests for the effect-size and validation plots.
'''

import numpy as np
import pytest
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import spm1d


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close('all')


def _ttest2():
    from scipy.ndimage import gaussian_filter1d
    rng = np.random.default_rng( 0 )
    y   = gaussian_filter1d( rng.standard_normal( (10, 101) ), 5, axis=1 )
    y[5:, 30:50] += 1.0
    return spm1d.stats.ttest2( y[5:], y[:5] ).inference( 0.05 )


def test_effectsize_plot_1d():
    es = _ttest2().effect_size()
    ax = es.plot()
    assert ax.get_ylabel() == es.name
    assert any( len(ln.get_xdata()) == 101 for ln in ax.lines )


def test_effectsize_plot_0d():
    rng = np.random.default_rng( 1 )
    es  = spm1d.stats.ttest( rng.standard_normal(12) + 0.5 ).effect_size()
    ax  = es.plot()
    assert len( ax.patches ) == 1
    assert ax.get_xticks().size == 0


def test_cluster_patches_are_drawn_by_the_plot_layer():
    ti  = _ttest2()
    assert len( ti.clusters ) > 0
    fig, ax = plt.subplots()
    ti.plot( ax=ax )
    assert len( ax.patches ) == len( ti.clusters )


def test_validation_plots():
    import warnings
    from spm1d.util._val._ui import val_ttest, val_anova2
    with warnings.catch_warnings():
        warnings.simplefilter( 'ignore' )
        r  = val_ttest( 8, niter=20, valtype='z', progress_bar=False ).results
        rm = val_anova2( np.array([[5,5],[5,5]]), np.array([[1,1],[1,1]]), niter=20, valtype='p', progress_bar=False ).results
    ax  = spm1d.plot.plot_validation( r, show=False )
    assert len( ax.patches ) == 21                 # the histogram bars
    axs = spm1d.plot.plot_validation_multi( rm, show=False )
    assert axs.size >= rm.m
