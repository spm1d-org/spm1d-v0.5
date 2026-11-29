'''
Saving a result with a long field.
'''
import numpy as np
import pytest
import h5py
import spm1d


def test_a_long_field_round_trips(tmp_path):
    rng = np.random.default_rng( 0 )
    y   = rng.standard_normal( (35, 365) )
    A   = np.repeat( [0, 1, 2], [12, 12, 11] )
    F   = spm1d.stats.anova1( y, A, cov_model='iid' )
    for obj in (F, F.inference( 0.05 )):
        spm1d.io.save( tmp_path / 'w.h5', obj )
        back = spm1d.io.load( tmp_path / 'w.h5' )
        assert back == obj
    with h5py.File( tmp_path / 'w.h5', 'r' ) as f:
        assert isinstance( f['spm/fit/y'], h5py.Dataset )         # 35 x 365 doubles: a dataset
        assert 'b' in f['spm/fit'].attrs                           # 3 x 365 doubles: an attribute


def test_small_results_are_still_all_attributes(tmp_path):
    y  = np.random.default_rng( 1 ).standard_normal( (10, 101) )
    ti = spm1d.stats.ttest( y ).inference( 0.05 )
    spm1d.io.save( tmp_path / 's.h5', ti )
    with h5py.File( tmp_path / 's.h5', 'r' ) as f:
        assert all( isinstance( f['spm'][k], h5py.Group ) for k in f['spm'].keys() )
        assert all( isinstance( f['spm/fit'][k], h5py.Group ) for k in f['spm/fit'].keys() )
    assert spm1d.io.load( tmp_path / 's.h5' ) == ti
