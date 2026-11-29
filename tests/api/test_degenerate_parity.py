'''
Univariate and multivariate procedures treat a degenerate node the same way.
'''

import warnings

import numpy as np
import pytest
import rft1d

import spm1d
from spm1d.exceptions import SPM1DError, SPM1DZeroVarianceError


Q       = 101
NODE    = 50
ROI_IN  = np.zeros(Q, bool);  ROI_IN[40:60] = True
ROI_OUT = np.zeros(Q, bool);  ROI_OUT[0:20] = True


def _uv(seed=0, const=None):
    np.random.seed(seed)
    y = rft1d.randn1d(12, Q, 10.0, pad=True)
    if const is not None:
        y[:, NODE] = const
    return y


def _mv(seed=0, const=None, I=3):
    np.random.seed(seed)
    y = np.dstack( [rft1d.randn1d(12, Q, 10.0, pad=True) for _ in range(I)] )
    if const is not None:
        y[:, NODE, :] = const
    return y


def test_uv_computes_at_a_constant_node():
    spm = spm1d.stats.ttest( _uv(const=1.0) )
    assert spm.z.shape == (Q,)


def test_mv_computes_at_a_constant_node():
    spm = spm1d.stats.hotellings( _mv(const=1.0) )
    assert spm.z.shape == (Q,)
    assert np.isnan( spm.z[NODE] )
    assert np.isfinite( spm.z[[0, 25, 75]] ).all()


@pytest.mark.parametrize('proc', ['hotellings', 'manova1', 'cca'])
def test_every_mv_procedure_computes_at_a_constant_node(proc):
    y    = _mv(const=1.0)
    args = {'hotellings': (y,),
            'manova1'   : (y, np.array([0, 1, 2] * 4)),
            'cca'       : (y, np.arange(12.))}[proc]
    spm = getattr(spm1d.stats, proc)( *args )
    assert np.isnan( spm.z[NODE] )


@pytest.mark.parametrize('proc,mv', [('ttest', False), ('hotellings', True),
                                     ('manova1', True), ('cca', True)])
def test_a_constant_node_outside_the_roi_is_allowed(proc, mv):
    y    = _mv(const=1.0) if mv else _uv(const=1.0)
    args = {'ttest'     : (y,),
            'hotellings': (y,),
            'manova1'   : (y, np.array([0, 1, 2] * 4)),
            'cca'       : (y, np.arange(12.))}[proc]
    spmi = getattr(spm1d.stats, proc)( *args ).inference(0.05, roi=ROI_OUT)
    assert np.isfinite( np.ravel(spmi.zc)[0] )


@pytest.mark.parametrize('proc,mv', [('ttest', False), ('hotellings', True),
                                     ('manova1', True), ('cca', True)])
def test_a_constant_node_inside_the_roi_is_refused(proc, mv):
    y    = _mv(const=1.0) if mv else _uv(const=1.0)
    args = {'ttest'     : (y,),
            'hotellings': (y,),
            'manova1'   : (y, np.array([0, 1, 2] * 4)),
            'cca'       : (y, np.arange(12.))}[proc]
    with pytest.raises(SPM1DZeroVarianceError):
        getattr(spm1d.stats, proc)( *args ).inference(0.05, roi=ROI_IN)


@pytest.mark.parametrize('proc,mv', [('ttest', False), ('hotellings', True),
                                     ('manova1', True), ('cca', True)])
def test_no_roi_means_the_whole_field(proc, mv):
    y    = _mv(const=1.0) if mv else _uv(const=1.0)
    args = {'ttest'     : (y,),
            'hotellings': (y,),
            'manova1'   : (y, np.array([0, 1, 2] * 4)),
            'cca'       : (y, np.arange(12.))}[proc]
    with pytest.raises(SPM1DZeroVarianceError):
        getattr(spm1d.stats, proc)( *args ).inference(0.05)


def test_collinear_components_outside_the_roi_are_allowed():
    y = _mv()
    y[:, NODE, 2] = y[:, NODE, 1]
    spmi = spm1d.stats.hotellings( y ).inference(0.05, roi=ROI_OUT)
    assert np.isfinite( np.ravel(spmi.zc)[0] )


def test_collinear_components_inside_the_roi_are_refused():
    y = _mv()
    y[:, NODE, 2] = y[:, NODE, 1]
    with pytest.raises(SPM1DError, match='not finite'):
        spm1d.stats.hotellings( y ).inference(0.05, roi=ROI_IN)


def test_collinear_0d_is_refused_at_inference_not_before():
    y = np.random.randn(12, 3)
    y[:, 2] = y[:, 1]
    spm = spm1d.stats.hotellings( y )
    with pytest.raises(SPM1DError, match='not finite'):
        spm.inference(0.05)


@pytest.mark.parametrize('proc,mv', [('ttest', False), ('hotellings', True)])
def test_0d_constant_data_is_refused(proc, mv):
    y = np.ones((12, 3)) if mv else np.ones(12)
    with pytest.raises(SPM1DZeroVarianceError):
        getattr(spm1d.stats, proc)( y ).inference(0.05)


def test_0d_mv_one_constant_component_is_refused():
    y = np.random.randn(12, 3)
    y[:, 1] = 2.0
    with pytest.raises(SPM1DZeroVarianceError):
        spm1d.stats.hotellings( y ).inference(0.05)


@pytest.mark.parametrize('proc,mv', [('ttest2', False), ('hotellings2', True),
                                     ('ttest_paired', False),
                                     ('hotellings_paired', True)])
def test_one_group_constant_is_not_degenerate(proc, mv):
    y0 = _mv(0, const=1.0) if mv else _uv(0, const=1.0)
    y1 = _mv(1) if mv else _uv(1)
    spm = getattr(spm1d.stats, proc)( y0, y1 )
    assert np.isfinite( spm.z[NODE] )
    assert np.isfinite( np.ravel( spm.inference(0.05).zc )[0] )


def test_both_groups_constant_is_refused():
    y0, y1 = _uv(0, const=1.0), _uv(1, const=2.0)
    with pytest.raises(SPM1DZeroVarianceError):
        spm1d.stats.ttest2( y0, y1 ).inference(0.05)


def test_both_groups_constant_outside_the_roi_is_allowed():
    y0, y1 = _uv(0, const=1.0), _uv(1, const=2.0)
    spmi = spm1d.stats.ttest2( y0, y1 ).inference(0.05, roi=ROI_OUT)
    assert np.isfinite( np.ravel(spmi.zc)[0] )


def test_the_criterion_is_relative_not_exact_zero():
    spm = spm1d.stats.ttest2( _uv(0, const=1.0), _uv(1, const=2.0) )
    e   = np.asarray( spm.fit.e, dtype=float )
    assert e.var(axis=0)[NODE] > 0          # not exactly zero
    assert spm._zero_variance_nodes()[NODE] # but caught anyway


def test_one_group_constant_is_still_allowed_by_the_new_criterion():
    spm = spm1d.stats.ttest2( _uv(0, const=1.0), _uv(1) )
    assert not spm._zero_variance_nodes()[NODE]


def test_saturated_repeated_measures_is_not_flagged():
    J = 24
    A = np.repeat(np.arange(2), 12)
    B = np.tile(np.repeat(np.arange(2), 6), 2)
    S = np.tile(np.arange(6), 4)
    np.random.seed(0)
    y = rft1d.randn1d(J, Q, 10.0, pad=True)
    out = spm1d.stats.anova2rm(y, A, B, S, cov_model='iid')
    for spm in out:
        assert not spm._zero_variance_nodes().any()
        assert np.isfinite( np.ravel( spm.inference(0.05).zc )[0] )


def test_the_saturated_design_still_catches_a_genuinely_constant_node():
    J = 24
    A = np.repeat(np.arange(2), 12)
    B = np.tile(np.repeat(np.arange(2), 6), 2)
    S = np.tile(np.arange(6), 4)
    np.random.seed(0)
    y = rft1d.randn1d(J, Q, 10.0, pad=True)
    y[:, NODE] = 1.0
    out = spm1d.stats.anova2rm(y, A, B, S, cov_model='iid')
    assert out[0]._zero_variance_nodes()[NODE]


def test_ordinary_data_is_never_flagged():
    for spm in [spm1d.stats.ttest( _uv(3) ),
                spm1d.stats.ttest2( _uv(3), _uv(4) ),
                spm1d.stats.regress( _uv(3), np.arange(12.) ),
                spm1d.stats.hotellings( _mv(3) )]:
        assert not spm._zero_variance_nodes().any()
