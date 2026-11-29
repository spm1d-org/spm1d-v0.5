'''
0D and 1D discrimination of the dependent variable.
'''

import warnings

import numpy as np
import pytest
import rft1d

import spm1d
from spm1d.exceptions import SPM1DError, SPM1DSingleObservationError, SPM1DDimensionWarning
from spm1d.stats._argchecks import (Checker, _roughness, _is_monotone,
                                    _ROUGHNESS_CUT)


def _iid(J, seed=0):
    return np.random.default_rng(seed).standard_normal(J)


def _continuum(Q, fwhm=None, seed=0):
    np.random.seed(seed)
    return rft1d.randn1d(1, Q, fwhm or (0.1 * Q), pad=True)


@pytest.mark.parametrize('Q', [2, 11, 101, 200])
def test_single_observation_raises(Q):
    with pytest.raises(SPM1DSingleObservationError):
        spm1d.stats.ttest( np.random.randn(1, Q) )


def test_single_observation_message_explains_the_convention():
    with pytest.raises(SPM1DSingleObservationError) as e:
        spm1d.stats.ttest( np.random.randn(1, 101) )
    msg = str( e.value )
    assert 'univariate procedure' in msg
    assert '(1, 101)' in msg
    assert 'where j and q are the numbers of observations and domain points' in msg.lower()


def test_single_observation_is_an_spm1d_error():
    with pytest.raises(SPM1DError):
        spm1d.stats.ttest( np.random.randn(1, 101) )


def test_single_observation_beats_the_df_message():
    with pytest.raises(SPM1DSingleObservationError) as e:
        spm1d.stats.ttest( np.random.randn(1, 101) )
    assert 'degrees of freedom' not in str( e.value )


@pytest.mark.parametrize('proc,args', [
    ('ttest',   lambda y: (y,)),
    ('regress', lambda y: (y, np.arange(1.))),
])
def test_single_observation_across_procedures(proc, args):
    y = np.random.randn(1, 101)
    with pytest.raises(SPM1DSingleObservationError):
        getattr(spm1d.stats, proc)( *args(y) )


def test_single_observation_ttest2_names_the_argument():
    with pytest.raises(SPM1DSingleObservationError) as e:
        spm1d.stats.ttest2( np.random.randn(1, 101), np.random.randn(5, 101) )
    assert '"y0"' in str( e.value )


def test_column_vector_is_not_a_single_observation():
    spm1d.stats.ttest( np.random.randn(20, 1) )


@pytest.mark.parametrize('Q', [50, 101, 200])
def test_continuum_submitted_whole_warns(Q):
    with pytest.warns(SPM1DDimensionWarning):
        spm1d.stats.ttest( _continuum(Q) )


def test_the_warning_does_not_stop_the_test():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', SPM1DDimensionWarning)
        spm = spm1d.stats.ttest( _continuum(101) )
    assert np.ndim( spm.z ) == 0


def test_the_warning_is_silenceable_by_category():
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        warnings.simplefilter('ignore', SPM1DDimensionWarning)
        spm1d.stats.ttest( _continuum(101) )


@pytest.mark.parametrize('J', [8, 20, 50, 200])
def test_unordered_scalar_sample_is_silent(J):
    with warnings.catch_warnings():
        warnings.simplefilter('error', SPM1DDimensionWarning)
        spm1d.stats.ttest( _iid(J) )


@pytest.mark.parametrize('J', [20, 50, 200])
def test_sorted_scalar_sample_is_silent(J):
    with warnings.catch_warnings():
        warnings.simplefilter('error', SPM1DDimensionWarning)
        spm1d.stats.ttest( np.sort( _iid(J) ) )


@pytest.mark.parametrize('slope', [0.05, 0.25, 1.0])
def test_trended_scalar_sample_is_silent(slope):
    y = _iid(200) + slope * np.arange(200)
    with warnings.catch_warnings():
        warnings.simplefilter('error', SPM1DDimensionWarning)
        spm1d.stats.ttest( y )


def test_short_arrays_are_silent():
    for J in range(2, 6):
        with warnings.catch_warnings():
            warnings.simplefilter('error', SPM1DDimensionWarning)
            spm1d.stats.ttest( _iid(J) )


def test_constant_array_does_not_warn_here():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(SPM1DError):
            spm1d.stats.ttest( np.ones(20) ).inference(0.05)


@pytest.mark.parametrize('proc', ['ttest', 'regress', 'anova1'])
def test_warning_reaches_every_wired_procedure(proc):
    y = _continuum(101)
    args = {'ttest'  : (y,),
            'regress': (y, np.arange(101.)),
            'anova1' : (y, np.array( [0, 1, 2] * 33 + [0, 1] ))}[proc]
    with pytest.warns(SPM1DDimensionWarning):
        getattr(spm1d.stats, proc)( *args )


def test_ordinary_1d_data_is_untouched():
    np.random.seed(0)
    y = rft1d.randn1d(20, 101, 10.0, pad=True)
    with warnings.catch_warnings():
        warnings.simplefilter('error', SPM1DDimensionWarning)
        spm = spm1d.stats.ttest( y )
    assert spm.z.shape == (101,)


def test_roughness_of_independent_values_is_about_two():
    r = [_roughness( _iid(200, seed=i) ) for i in range(200)]
    assert 1.8 < np.median(r) < 2.2


def test_roughness_of_a_continuum_is_near_zero():
    np.random.seed(0)
    y = rft1d.randn1d(200, 101, 10.0, pad=True)
    r = [_roughness(yy) for yy in y]
    assert np.median(r) < 0.2
    assert max(r) < _ROUGHNESS_CUT


def test_roughness_is_undefined_for_short_or_linear_arrays():
    assert _roughness( np.arange(3.) ) is None      # too short
    assert _roughness( np.arange(50.) ) is None     # linear: only rounding noise left
    assert _roughness( np.ones(50) ) is None        # no variance


def test_roughness_ignores_the_linear_trend():
    y  = _iid(100)
    r0 = _roughness( y )
    r1 = _roughness( y + 3.0 * np.arange(100) )
    assert abs(r0 - r1) < 0.05


def test_is_monotone():
    assert _is_monotone( np.arange(10.) )
    assert _is_monotone( -np.arange(10.) )
    assert _is_monotone( np.ones(10) )
    assert not _is_monotone( np.array([0., 1., 0.]) )


def _mv_continuum(Q, I=3, fwhm=None, seed=0):
    """One observation: (Q,I)."""
    np.random.seed(seed)
    return np.column_stack( [rft1d.randn1d(1, Q, fwhm or (0.1 * Q), pad=True)
                             for _ in range(I)] )


def _mv_iid(J, I=3, seed=0):
    return np.random.default_rng(seed).standard_normal( (J, I) )


@pytest.mark.parametrize('shape', [(1, 3), (1, 101, 3)])
def test_mv_single_observation_raises(shape):
    with pytest.raises(SPM1DSingleObservationError):
        spm1d.stats.hotellings( np.random.randn(*shape) )


def test_mv_message_states_the_multivariate_convention():
    with pytest.raises(SPM1DSingleObservationError) as e:
        spm1d.stats.hotellings( np.random.randn(1, 101, 3) )
    msg = str( e.value )
    assert 'multivariate procedure' in msg
    assert '(J,Q,I)' in msg
    assert '(1, 101, 3)' in msg


def test_mv_0d_single_observation_says_vector_not_continuum():
    with pytest.raises(SPM1DSingleObservationError) as e:
        spm1d.stats.hotellings( np.random.randn(1, 3) )
    assert '(1, 3)' in str( e.value )
    assert 'continuum' not in str( e.value )


def test_mv_single_observation_beats_the_df_message():
    with pytest.raises(SPM1DSingleObservationError) as e:
        spm1d.stats.hotellings( np.random.randn(1, 101, 3) )
    assert 'degrees of freedom' not in str( e.value )


@pytest.mark.parametrize('Q', [50, 101, 200])
def test_mv_continuum_submitted_whole_warns(Q):
    with pytest.warns(SPM1DDimensionWarning):
        spm1d.stats.hotellings( _mv_continuum(Q) )


@pytest.mark.parametrize('J', [10, 20, 50, 200])
def test_mv_0d_sample_is_silent(J):
    with warnings.catch_warnings():
        warnings.simplefilter('error', SPM1DDimensionWarning)
        spm1d.stats.hotellings( _mv_iid(J) )


def test_mv_0d_sample_sorted_on_one_component_is_silent():
    y = _mv_iid(200)
    y = y[ np.argsort( y[:, 0] ) ]
    with warnings.catch_warnings():
        warnings.simplefilter('error', SPM1DDimensionWarning)
        spm1d.stats.hotellings( y )


def test_mv_warning_needs_every_component_to_be_smooth():
    y = _mv_iid(101)
    y[:, 0] = _mv_continuum(101, I=1)[:, 0]
    with warnings.catch_warnings():
        warnings.simplefilter('error', SPM1DDimensionWarning)
        spm1d.stats.hotellings( y )


@pytest.mark.parametrize('proc', ['hotellings', 'hotellings2',
                                  'hotellings_paired', 'manova1', 'cca'])
def test_mv_check_reaches_every_procedure(proc):
    y = np.random.randn(1, 101, 3)
    o = np.random.randn(8, 101, 3)
    args = {'hotellings'       : (y,),
            'hotellings2'      : (y, o),
            'hotellings_paired': (y, y),
            'manova1'          : (y, np.array([0])),
            'cca'              : (y, np.array([0.]))}[proc]
    with pytest.raises(SPM1DSingleObservationError):
        getattr(spm1d.stats, proc)( *args )


def test_mv_ordinary_data_is_untouched():
    np.random.seed(0)
    y = np.dstack( [rft1d.randn1d(20, 101, 10.0, pad=True) for _ in range(3)] )
    with warnings.catch_warnings():
        warnings.simplefilter('error', SPM1DDimensionWarning)
        spm = spm1d.stats.hotellings( y )
    assert spm.z.shape == (101,)


def test_mv_0d_ordinary_data_is_untouched():
    with warnings.catch_warnings():
        warnings.simplefilter('error', SPM1DDimensionWarning)
        spm = spm1d.stats.hotellings( _mv_iid(20) )
    assert np.ndim( spm.z ) == 0


def test_mv_wrong_ndim_still_gets_the_design_message():
    with pytest.raises(SPM1DError) as e:
        spm1d.stats.hotellings( np.random.randn(20) )
    assert 'multivariate procedure' in str( e.value )


def test_univariate_rule_is_not_applied_to_multivariate_data():
    c = Checker()
    with warnings.catch_warnings():
        warnings.simplefilter('error', SPM1DDimensionWarning)
        c.check_dvdim( _mv_iid(200), 'y', mv=True )


def test_mv_flag_requires_the_explicit_keyword():
    c = Checker()
    with pytest.raises(SPM1DSingleObservationError) as e:
        c.check_dvdim( np.random.randn(1, 3), 'y' )
    assert 'univariate procedure' in str( e.value )
    with pytest.raises(SPM1DSingleObservationError) as e:
        c.check_dvdim( np.random.randn(1, 3), 'y', mv=True )
    assert 'multivariate procedure' in str( e.value )
