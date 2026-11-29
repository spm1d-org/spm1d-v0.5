'''
Regression tests for small package defects.
'''

import os
import tempfile
import numpy as np
import pytest
import matplotlib
matplotlib.use( 'Agg' )
from matplotlib import pyplot as plt
import rft1d
import spm1d
from spm1d import rng, stats
from spm1d.exceptions import SPM1DError, SPM1DUserWarning, SPM1DDeprecationWarning


Q = 101
q = np.arange( Q )


@pytest.fixture(scope='module')
def t2():
    y, A = rng.anova1( nlevels=2, nsubj=10, Q=Q, fwhm=20, mu=[0 * q, 2.0 * np.exp( -0.5 * ((q - 55) / 12.0)**2 )], sd=1, seed=3 )
    return stats.ttest2( y[A == 0], y[A == 1], cov_model='iid' )


def _wrapped_result(method='rft'):
    bump = 3.0 * ( np.exp( -0.5 * (q / 4.0)**2 ) + np.exp( -0.5 * ((q - 100) / 4.0)**2 ) )
    np.random.seed( 0 )
    y    = rft1d.randn1d( 12, Q, 10.0, pad=True ) + bump
    kw   = dict( nperm=200 ) if method == 'perm' else {}
    spmi = stats.ttest( y, 0 ).inference( 0.05, method=method, circular=True, **kw )
    assert any( c.iswrapped for c in spmi.clusters )
    return spmi


@pytest.mark.parametrize( 'metric', ['MaxClusterExtent', 'MaxClusterHeight', 'MaxClusterIntegral'] )
def test_every_cluster_metric_runs(t2, metric):
    ti = t2.inference( 0.05, method='perm', nperm=200, cluster_metric=metric )
    assert ti.nclusters >= 1
    for c in ti.clusters:
        assert c.metric > 0
        assert 0 <= c.p <= 1
    assert ti.Z2.shape == (200,)


def test_cluster_metric_values_match_the_cluster_geometry(t2):
    ti = t2.inference( 0.05, method='perm', nperm=100, cluster_metric='MaxClusterIntegral' )
    c  = ti.clusters[0]
    assert c.metric == pytest.approx( c.integral )
    assert c.metric_type == 'integral'
    ti = t2.inference( 0.05, method='perm', nperm=100, cluster_metric='MaxClusterHeight' )
    c  = ti.clusters[0]
    assert c.metric == pytest.approx( abs( c.max ) )


def test_integral_metric_is_positive_for_a_negative_cluster(t2):
    ti = t2.inference( 0.05, method='perm', nperm=100, dirn=-1, cluster_metric='MaxClusterIntegral' )
    for c in ti.clusters:
        assert c.sign == -1
        assert c.metric > 0


def test_trapz():
    assert spm1d.geom.trapz( [0, 1, 0] ) == 1.0
    assert spm1d.geom.trapz( [2.0] ) == 2.0
    y = np.random.default_rng( 0 ).standard_normal( 50 )
    assert spm1d.geom.trapz( y ) == pytest.approx( 0.5 * (y[1:] + y[:-1]).sum() )


def test_manova1_1d_perm_runs():
    y = np.random.default_rng( 0 ).standard_normal( (30, Q, 2) )
    A = np.repeat( [0, 1, 2], 10 )
    Fi = stats.manova1( y, A ).inference( 0.05, method='perm', nperm=50 )
    assert Fi.zc > 0


def test_stats_c_is_reachable_after_import_spm1d():
    import subprocess, sys
    code = 'import spm1d, numpy as np; print( type( spm1d.stats.c.ttest( np.random.randn(8, 5), 0 ) ).__name__ )'
    out  = subprocess.run( [sys.executable, '-c', code], capture_output=True, text=True, check=True )
    assert out.stdout.strip() == 'SPM1D'


@pytest.mark.parametrize( 'method', ['rft', 'perm'] )
def test_wrapped_cluster_plotting_and_saving(method):
    spmi = _wrapped_result( method )
    ax   = plt.figure().gca()
    spm1d.plot.plot_cluster_patches( spmi, ax=ax )
    spm1d.plot.plot_cluster_bars( spmi, ax=plt.figure().gca(), pvalues=True )
    spm1d.plot.plot_cluster_barh( spmi, ax=plt.figure().gca(), loc='below' )
    plt.close( 'all' )
    with tempfile.TemporaryDirectory() as d:
        fpath = os.path.join( d, 'wrapped.h5' )
        spm1d.io.save( fpath, spmi )
        loaded = spm1d.io.load( fpath )
    assert loaded.nclusters == spmi.nclusters
    c0, c1 = spmi.clusters[0], loaded.clusters[0]
    assert c1.iswrapped
    assert c1.extent == pytest.approx( c0.extent )
    assert c1.endpoints == pytest.approx( c0.endpoints )
    assert (c1.p is None and c0.p is None) or (c1.p == pytest.approx( c0.p ))


def test_wrapped_cluster_has_two_bar_segments():
    spmi = _wrapped_result()
    c    = [c for c in spmi.clusters if c.iswrapped][0]
    assert len( c._bbars ) == 2
    assert c._bbar in c._bbars


def test_plot_with_an_infinite_fdr_threshold():
    np.random.seed( 0 )
    y    = rft1d.randn1d( 8, Q, 20.0, pad=True )
    spmi = stats.ttest( y, 0 ).inference( 0.05, method='fdr' )
    assert spmi.zc == np.inf
    spmi.plot( ax=plt.figure().gca() )
    assert spmi.plot_threshold_label() is None
    plt.close( 'all' )


def test_plot_thresh_false_draws_no_threshold_line(t2):
    ti = t2.inference( 0.05 )
    ax = plt.figure().gca()
    spm1d.plot.plot_spmi( ti, ax=ax, plot_thresh=False )
    n0 = len( ax.lines )
    ax = plt.figure().gca()
    spm1d.plot.plot_spmi( ti, ax=ax, plot_thresh=True )
    assert len( ax.lines ) == n0 + 2
    plt.close( 'all' )


def test_threshold_label_lower(t2):
    ti = t2.inference( 0.05 )
    ax = plt.figure().gca()
    ti.plot( ax=ax )
    hu = spm1d.plot.plot_spmi_threshold_label( ti, ax=ax )
    hl = spm1d.plot.plot_spmi_threshold_label( ti, ax=ax, lower=True )
    assert hu.get_position()[1] > 0
    assert hl.get_position()[1] < 0
    plt.close( 'all' )


def test_plot_p_values_warns_on_too_few_offsets():
    mu = 3.0 * np.exp( -0.5 * ((q - 25) / 8.0)**2 ) - 3.0 * np.exp( -0.5 * ((q - 75) / 8.0)**2 )
    np.random.seed( 0 )
    y  = rft1d.randn1d( 12, Q, 15.0, pad=True ) + mu
    ti = stats.ttest( y, 0 ).inference( 0.05, dirn=0 )
    assert ti.nclusters == 2
    ax = plt.figure().gca()
    ti.plot( ax=ax )
    with pytest.warns( SPM1DUserWarning ):
        ti.plot_p_values( ax=ax, offsets=[(0, 0)] )
    plt.close( 'all' )


def test_errorcloud_and_mean_sd_accept_lists():
    ax = plt.figure().gca()
    spm1d.plot.plot_errorcloud( list( np.zeros( 20 ) ), list( np.ones( 20 ) ), ax=ax )
    spm1d.plot.plot_mean_sd( [list( r ) for r in np.random.randn( 5, 20 )], ax=ax )
    plt.close( 'all' )


def test_eqvartest_validates_alt_and_accepts_lists():
    np.random.seed( 0 )
    y0 = rft1d.randn1d( 6, Q, 15.0, pad=True )
    y1 = rft1d.randn1d( 6, Q, 15.0, pad=True )
    with pytest.raises( SPM1DError ):
        stats.eqvartest( y0, y1, alt='less' )
    a = stats.eqvartest( y0.tolist(), y1.tolist(), alt='greater' ).inference( 0.05 )
    b = stats.eqvartest( y0, y1, alt='greater' ).inference( 0.05 )
    assert a.zc == pytest.approx( b.zc )


def test_ismultigroup_is_false_for_repeated_measures_designs():
    y, A, S = rng.anova1rm( nlevels=3, nsubj=5, Q=1, seed=0 )
    assert not stats.anova1rm( y, A, S, cov_model='iid' ).ismultigroup
    y, A, B, S = rng.anova2rm( nlevels=(2, 2), nsubj=5, Q=1, seed=0 )
    assert not stats.anova2rm( y, A, B, S, cov_model='iid' )[0].ismultigroup
    y, A, B = rng.anova2( nlevels=(2, 2), nsubj=5, Q=1, seed=0 )
    assert stats.anova2( y, A, B )[0].ismultigroup


def test_val_passes_alpha_through():
    v = spm1d.util._val.val_ttest( 8, niter=20, alpha=0.01, progress_bar=False )
    assert v.alpha == 0.01
    v = spm1d.util._val.val_ttest( 8, niter=20, alpha=0.01, valtype='z', progress_bar=False )
    from scipy.stats import t
    assert v.u == pytest.approx( t.isf( 0.01, 7 ) )


@pytest.mark.parametrize( 'fn', ['rft', 'fdr', 'bonf', 'uncorr', 'param'] )
def test_prob_functions_raise_spm1d_error_for_an_unknown_stat(fn):
    z = np.zeros( 5 ) if fn != 'param' else 1.0
    f = getattr( spm1d.prob, fn )
    with pytest.raises( SPM1DError, match='Unknown statistic' ):
        if fn == 'rft':
            f( 'Z', z, (1, 9), 10.0, (1, 5) )
        else:
            f( 'Z', z, (1, 9) )


def test_fdr_validates_approach():
    with pytest.raises( SPM1DError, match='approach' ):
        spm1d.prob.fdr( 'T', np.zeros( 5 ), (1, 9), approach='xx' )


def test_bonf_helpers_return_floats():
    for v in [spm1d.prob.p_corrected_bonf( 0.0, 5 ), spm1d.prob.p_corrected_bonf( 2.0, 5 ), spm1d.prob.p_corrected_bonf( 0.03, 8 ),
              spm1d.prob.p_critical_bonf( 0.0, 5 ), spm1d.prob.p_critical_bonf( 1.5, 5 ), spm1d.prob.p_critical_bonf( 0.05, 20 )]:
        assert isinstance( v, float )


def test_two_tailed_rft_cluster_p_is_capped_at_one():
    np.random.seed( 0 )
    y    = rft1d.randn1d( 8, Q, 20.0, pad=True ) + 3.0
    spmi = stats.ttest( y, 0 ).inference( 0.05, dirn=0, _zc=0.5 )
    for p in spmi.p_cluster:
        assert p <= 1.0
    assert spmi.p_set is None or spmi.p_set <= 1.0


def test_ci_twosample_has_no_cov_model():
    import inspect
    params = inspect.signature( stats.ci_twosample ).parameters
    assert 'cov_model' not in params
    assert 'equal_var' not in params


def test_interp_warns_and_names_registration1d():
    with pytest.warns( SPM1DDeprecationWarning, match='registration1d' ):
        spm1d.util.interp( np.random.rand( 51 ), Q=101 )
