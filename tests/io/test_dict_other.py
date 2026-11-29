'''
_to_dict on result objects without an HDF5 writer.
'''

import numpy as np
import pytest
import spm1d

ALLOWED = (type(None), bool, int, float, str, np.ndarray)


def _check_values(d):
    assert isinstance( d, dict )
    for k, v in d.items():
        assert isinstance( k, str )
        if isinstance( v, dict ):
            _check_values( v )
        elif isinstance( v, list ):
            for x in v:
                if isinstance( x, dict ):
                    _check_values( x )
                else:
                    assert isinstance( x, ALLOWED ) or isinstance( x, list )
        else:
            assert isinstance( v, ALLOWED ), (k, type(v))


@pytest.fixture( scope='module' )
def data():
    yA, yB = spm1d.rng.ttest2( nsubj=(8, 9), Q=101, fwhm=20, seed=0 )
    y, A   = spm1d.rng.anova1( nsubj=(8, 8, 8), Q=101, fwhm=20, mu=[0, 0, 3], seed=0 )   # an effect:  posthoc() needs a rejected omnibus test
    return yA, yB, y, A


def test_posthoc_list(data):
    yA, yB, y, A = data
    ph = spm1d.stats.anova1( y, A ).inference( 0.05 ).posthoc( correction='bonf' )
    d  = ph._to_dict()
    _check_values( d )
    assert d['class'] == 'SPMPostHocList'
    assert d['labels'] == list( ph.labels )
    assert d['correction'] == 'bonf'
    assert d['ncomparisons'] == len( ph ) == len( d['comparisons'] )
    assert np.array_equal( d['comparisons'][0]['teststat']['z'], ph[0].z )
    assert isinstance( d['omnibus'], dict ) and d['omnibus']['dim'] == 1


def test_posthoc_list_0d(data):
    yA, yB, y, A = data
    ph = spm1d.stats.anova1( y[:, 50], A ).inference( 0.05 ).posthoc()
    d  = ph._to_dict()
    _check_values( d )
    assert len( d['comparisons'] ) == 3 and d['omnibus']['dim'] == 0


def test_posthoc_list_mv():
    y, A = spm1d.rng.manova1( nsubj=(8, 8, 8), Q=101, fwhm=20, ncomp=2, mu=[0, 0, 3], seed=0 )
    ph   = spm1d.stats.manova1( y, A ).inference( 0.05 ).posthoc()
    d    = ph._to_dict()
    _check_values( d )
    assert d['class'] == 'SPMPostHocListMV' and 'zc' in d


@pytest.mark.parametrize( 'dim', [0, 1] )
def test_effect_size(data, dim):
    yA, yB, y, A = data
    es = spm1d.stats.ttest2( yA, yB ).effect_size() if dim else spm1d.stats.anova1( y[:, 50], A ).effect_size()
    d  = es._to_dict()
    _check_values( d )
    assert d['class'] == 'EffectSize' and d['dim'] == dim and d['name'] == es.name
    if dim:
        assert np.array_equal( d['d'], es.d ) and np.array_equal( d['g'], es.g )
    else:
        assert d['eta2'] == es.eta2 and d['d'] is None


def test_confidence_intervals(data):
    yA, yB, y, A = data
    y1, y0 = spm1d.rng.ttest_paired( nsubj=8, Q=101, fwhm=20, seed=0 )
    cis = [ spm1d.stats.ci_onesample( yA ), spm1d.stats.ci_onesample( yA[:, 50] ),
            spm1d.stats.ci_pairedsample( y1, y0 ), spm1d.stats.ci_pairedsample( y1, y0, datum='meanA', mu='meanB' ),
            spm1d.stats.ci_twosample( yA, yB ), spm1d.stats.ci_twosample( yA[:, 50], yB[:, 50] ),
            spm1d.stats.ci_twosample( yA, yB, datum='meanA', mu='tailB' ) ]
    for ci in cis:
        d = ci._to_dict()
        _check_values( d )
        assert d['class'] == type( ci ).__name__
        assert d['alpha'] == ci.alpha and d['h0reject'] == ci.h0reject and d['zc'] == ci.zc
        assert 'zstar' not in d and 'hstar' not in d
        for k in ('ci', 'ciA', 'mean', 'meanA'):
            if hasattr( ci, k ):
                assert np.array_equal( d[k], getattr( ci, k ) )


def test_sphericity_and_eqvar(data):
    yA, yB, y, A = data
    yr, Ar, Sr = spm1d.rng.anova1rm( nsubj=8, nlevels=3, Q=101, fwhm=20, seed=0 )
    objs = [ spm1d.stats.anova1rm( yr, Ar, Sr ).test_sphericity(),
             spm1d.stats.anova1rm( yr[:, 50], Ar, Sr ).test_sphericity(),
             spm1d.stats.anova1( y, A ).test_eqvar(),
             spm1d.stats.anova1( y[:, 50], A ).test_eqvar() ]
    for o in objs:
        d = o._to_dict()
        _check_values( d )
        assert d['class'] == type( o ).__name__ and d['STAT'] == 'X2'
        assert np.array_equal( d['z'], o.z ) and d['p'] == o.p
    lst = spm1d.stats.anova2rm( *spm1d.rng.anova2rm( nsubj=8, Q=101, fwhm=20, seed=0 ) ).test_sphericity()
    d   = lst._to_dict()
    _check_values( d )
    assert d['class'] == 'SphericityResultsList'
    assert d['effects'] == lst.effects and len( d['results'] ) == len( lst )
    assert d['results'][0]['class'] == 'SphericityResults1D'
