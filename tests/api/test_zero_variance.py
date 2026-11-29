'''
Constant nodes are refused at inference inside the tested region.
'''

import numpy as np
import pytest

import spm1d
from spm1d.exceptions import SPM1DError, SPM1DZeroVarianceError


Q = 41


def _y(seed=0):
    '''(12,41) with node 40 constant.'''
    y = np.random.RandomState(seed).randn(12, Q)
    y[:, 40] = 1.0
    return y


def test_the_error_is_an_spm1derror():
    assert issubclass(SPM1DZeroVarianceError, SPM1DError)


def test_fitting_is_allowed():
    spm = spm1d.stats.ttest( _y() )
    assert spm.z.shape == (Q,)


def test_a_constant_node_outside_the_roi_is_fine():
    roi = np.zeros(Q, bool)
    roi[5:20] = True                      # node 40 excluded
    spmi = spm1d.stats.ttest( _y() ).inference(0.05, roi=roi)
    assert hasattr(spmi, 'h0reject')


def test_a_constant_node_inside_the_roi_raises():
    roi = np.zeros(Q, bool)
    roi[30:Q] = True                      # node 40 included
    with pytest.raises(SPM1DZeroVarianceError, match='40'):
        spm1d.stats.ttest( _y() ).inference(0.05, roi=roi)


def test_no_roi_means_the_whole_field():
    with pytest.raises(SPM1DZeroVarianceError):
        spm1d.stats.ttest( _y() ).inference(0.05)


def test_the_message_says_where_and_what_to_do():
    with pytest.raises(SPM1DZeroVarianceError) as e:
        spm1d.stats.ttest( _y() ).inference(0.05)
    msg = str(e.value)
    assert '40' in msg, 'the offending node must be named'
    assert 'roi' in msg, 'the remedy must be named'


def test_it_applies_to_every_procedure_not_just_the_t_tests():
    y = np.random.RandomState(0).randn(24, Q)
    y[:, 40] = 3.0
    A = np.repeat(np.arange(3), 8)
    spm = spm1d.stats.anova1(y, A, cov_model='iid')
    with pytest.raises(SPM1DZeroVarianceError):
        spm.inference(0.05)
    roi = np.zeros(Q, bool)
    roi[0:20] = True
    assert hasattr( spm.inference(0.05, roi=roi), 'h0reject' )


def test_0d_data_with_no_variance():
    with pytest.raises(SPM1DZeroVarianceError):
        spm1d.stats.ttest( np.ones(10) ).inference(0.05)


def test_ordinary_data_is_untouched():
    y = np.random.RandomState(1).randn(12, Q)
    assert hasattr( spm1d.stats.ttest(y).inference(0.05), 'h0reject' )
    roi = np.zeros(Q, bool); roi[10:30] = True
    assert hasattr( spm1d.stats.ttest(y).inference(0.05, roi=roi), 'h0reject' )
