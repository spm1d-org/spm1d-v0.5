'''
Argument checks for the confidence-interval procedures and the normality test.
'''

import numpy as np
import pytest

import spm1d
from spm1d.exceptions import SPM1DError, SPM1DSingleObservationError


def _y(J=12, seed=0):
    return np.random.default_rng(seed).standard_normal(J)


def _Y(J=12, Q=101, seed=0):
    return np.random.default_rng(seed).standard_normal((J, Q))


def test_paired_length_mismatch_names_both_arguments():
    with pytest.raises(SPM1DError, match='"yA" has 12 observations but "yB" has 13'):
        spm1d.stats.ci_pairedsample( _y(12), _y(13, seed=1) )


@pytest.mark.parametrize('proc', ['ci_pairedsample', 'ci_twosample'])
def test_an_unknown_datum_is_refused(proc):
    with pytest.raises(SPM1DError, match='Unknown datum'):
        getattr(spm1d.stats, proc)( _y(), _y(seed=1), datum='nope' )


def test_normality_refuses_a_non_finite_residual():
    r = _y()
    r[0] = np.nan
    from spm1d.stats._diag.normality import normality_residuals
    with pytest.raises(SPM1DError, match='"r" contains 1 non-finite'):
        normality_residuals( r )


def test_normality_refuses_a_3d_array():
    from spm1d.stats._diag.normality import normality_residuals
    with pytest.raises(SPM1DError, match='"r" has shape'):
        normality_residuals( np.random.randn(12, 10, 3) )


def test_normality_refuses_a_single_observation():
    with pytest.raises(SPM1DSingleObservationError):
        spm1d.stats._diag.normality.normality_residuals( np.random.randn(1, 101) )


def test_the_ci_procedures_still_run():
    assert spm1d.stats.ci_onesample( _y() ) is not None
    assert spm1d.stats.ci_onesample( _Y() ) is not None
    assert spm1d.stats.ci_pairedsample( _y(), _y(seed=1) ) is not None
    assert spm1d.stats.ci_twosample( _y(12), _y(9, seed=1) ) is not None


def test_list_input_still_works():
    a = spm1d.stats.ci_onesample( list(_y()) )
    b = spm1d.stats.ci_onesample( _y() )
    assert a._get_ci() == pytest.approx( b._get_ci() )


def test_unequal_group_sizes_are_legal_in_the_two_sample_ci():
    assert spm1d.stats.ci_twosample( _Y(12), _Y(9, seed=1) ) is not None


def test_mismatched_q_is_refused_in_the_two_sample_ci():
    with pytest.raises(SPM1DError, match='Unequal number of nodes'):
        spm1d.stats.ci_twosample( _Y(12, 101), _Y(9, 55, seed=1) )


@pytest.mark.parametrize('proc', ['ci_pairedsample', 'ci_twosample'])
@pytest.mark.parametrize('oned', [False, True])
def test_datum_meana_works(proc, oned):
    a = _Y(12) if oned else _y(12)
    b = _Y(12, seed=1) if oned else _y(12, seed=1)
    ci = getattr(spm1d.stats, proc)( a, b, datum='meanA' )
    assert ci._datum_type == 'meanA'
    assert ci._criterion_type == 'meanB'
    assert ci.h0reject in (True, False)


@pytest.mark.parametrize('proc', ['ci_pairedsample', 'ci_twosample'])
def test_meana_mu_selects_the_comparison(proc):
    fn = getattr(spm1d.stats, proc)
    ci = fn( _y(), _y(seed=1), datum='meanA', mu='tailB' )
    assert ci._criterion_type == 'tailB'
    assert ci.ciB is not None
    lo, hi = ci.ciA
    assert (hi - lo) == pytest.approx( ci.hc )          # half-height intervals
    ci = fn( _y(), _y(seed=1), datum='meanA', mu='meanB' )
    assert ci._criterion_type == 'meanB' and ci.ciB is None
    with pytest.raises(SPM1DError, match='Unknown mu'):
        fn( _y(), _y(seed=1), datum='meanA', mu='tailsAB' )
    with pytest.raises(SPM1DError, match='Unknown mu'):
        fn( _y(), _y(seed=1), datum='meanA', mu=2.0 )


def test_meana_has_no_second_interval():
    ci = spm1d.stats.ci_pairedsample( _y(), _y(seed=1), datum='meanA' )
    assert ci.get_ciB() is None
    assert ci.get_ciB(asstr=True) is None
    assert ci.get_ciA(asstr=True).startswith('(')


def test_meana_summary_prints():
    ci = spm1d.stats.ci_pairedsample( _y(), _y(seed=1), datum='meanA' )
    s  = str( ci )
    assert 'meanA' in s and 'meanB' in s
