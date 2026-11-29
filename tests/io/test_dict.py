'''
Dictionary round trips for result objects.
'''

import json
import warnings

import numpy as np
import pytest

import spm1d
from spm1d._results._base import _SPM
from spm1d._results.lists import SPMList


ALLOWED = (type(None), bool, int, float, str, np.ndarray, list, tuple, dict)


def _check_values(d, path=''):
    for k, v in d.items():
        assert isinstance( k, str ), path + repr(k)
        assert isinstance( v, ALLOWED ), '%s%s: %s' % (path, k, type(v).__name__)
        if isinstance( v, dict ):
            _check_values( v, path + k + '/' )
        elif isinstance( v, (list, tuple) ):
            for x in v:
                assert isinstance( x, ALLOWED ), '%s%s: list holds %s' % (path, k, type(x).__name__)
                if isinstance( x, dict ):
                    _check_values( x, path + k + '[]/' )


def _json(d):
    '''The dictionary encodes to JSON once arrays are turned into lists.'''
    def default(o):
        if isinstance( o, np.ndarray ):
            return o.tolist()
        raise TypeError( type(o).__name__ )
    return json.dumps( d, default=default )


def _equal(a, b):
    if isinstance( a, list ):
        return type(a) == type(b) and len(a) == len(b) and all( x == y for x, y in zip(a, b) ) and a.effect_labels == b.effect_labels
    return a == b


def _roundtrip(obj):
    d    = obj._to_dict()
    _check_values( d )
    assert len( _json(d) ) > 0
    cls  = SPMList if isinstance(obj, list) else _SPM
    back = cls._from_dict( d )
    assert type( back ) is type( obj )
    assert _equal( back, obj ), type(obj).__name__
    return back


@pytest.fixture(scope='module')
def data():
    rng = np.random.default_rng( 0 )
    return dict(
        y0  = rng.standard_normal( 12 ),
        y1  = rng.standard_normal( (12, 101) ),
        x   = rng.standard_normal( 12 ),
        A   = np.repeat( [0, 1, 2], 4 ),
        B   = np.tile( [0, 1], 6 ),
        S   = np.repeat( np.arange(4), 3 ),
    )


@pytest.mark.parametrize('dim', [0, 1])
def test_ttest_family(data, dim):
    y = data['y%d' % dim]
    with warnings.catch_warnings():
        warnings.simplefilter( 'ignore' )
        t  = spm1d.stats.ttest( y )
        _roundtrip( t )
        _roundtrip( t.inference(0.05) )
        _roundtrip( t.inference(0.05, dirn=1) )
        _roundtrip( t.inference(0.05, method='perm', nperm=50) )
        _roundtrip( spm1d.stats.ttest2(y[:6], y[6:]).inference(0.05) )
        _roundtrip( spm1d.stats.ttest_paired(y[:6], y[6:]).inference(0.05) )
        _roundtrip( spm1d.stats.regress(y, data['x']).inference(0.05) )


@pytest.mark.parametrize('dim', [0, 1])
def test_anova_family(data, dim):
    y = data['y%d' % dim]
    with warnings.catch_warnings():
        warnings.simplefilter( 'ignore' )
        f  = spm1d.stats.anova1( y, data['A'] )
        _roundtrip( f )
        _roundtrip( f.inference(0.05) )
        _roundtrip( spm1d.stats.anova1rm( y, data['A'], data['S'] ).inference(0.05) )
        _roundtrip( spm1d.stats.ancova( y, data['A'], data['x'] ).inference(0.05) )
        FF = spm1d.stats.anova2( y, data['A'], data['B'] )
        _roundtrip( FF )
        _roundtrip( FF.inference(0.05) )
        _roundtrip( spm1d.stats.anova2( y, data['A'], data['B'], cov_model='iid' ).inference(0.05, method='perm', nperm=30) )
        _roundtrip( spm1d.stats.anova2onerm( y, data['A'], data['B'], data['S'] ).inference(0.05) )


def test_roi_survives(data):
    roi = np.zeros( 101, dtype=bool )
    roi[20:60] = True
    ti   = spm1d.stats.ttest( data['y1'] ).inference( 0.05, roi=roi )
    back = _roundtrip( ti )
    assert np.array_equal( back.roi, roi )
    assert np.array_equal( np.ma.getmaskarray(back.z), np.ma.getmaskarray(ti.z) )


def test_effect_label_override_survives(data):
    FF = spm1d.stats.anova2( data['y0'], data['A'], data['B'] )
    FF.set_effect_labels( ['a', 'b', 'ab'] )
    back = _roundtrip( FF )
    assert back.effect_labels == ('a', 'b', 'ab')


def test_rebuilt_inference_is_not_rerun(data):
    ti   = spm1d.stats.ttest( data['y1'] ).inference( 0.05, method='perm', nperm=40 )
    back = _SPM._from_dict( ti._to_dict() )
    assert back.zc == ti.zc
    assert np.array_equal( back._iresults.p_point, ti._iresults.p_point )


def test_rft_p_zmax_survives(data):
    ti   = spm1d.stats.ttest( data['y1'] ).inference( 0.05 )
    back = _SPM._from_dict( ti._to_dict() )
    assert back._iresults.p_point is None
    assert back.p_zmax == ti.p_zmax


def test_input_arguments_survive(data):
    t    = spm1d.stats.ttest( data['y0'] )
    back = _SPM._from_dict( t._to_dict() )
    assert back._args == t._args


def test_children_have_the_pair(data):
    ti = spm1d.stats.ttest( data['y1'] ).inference( 0.05 )
    for child in (ti.design, ti._model, ti.fit, ti._teststat, ti._iresults, ti._args):
        d = child._to_dict()
        _check_values( d )
        assert type( child )._from_dict( d ) == child, type(child).__name__


def test_a_fit_stores_only_what_it_cannot_recompute(data):
    y   = data['y1']
    t   = spm1d.stats.ttest( y )
    d   = t._to_dict()
    fit = d['fit']
    assert 'e' not in fit and 'sse' not in fit and 'mse' not in fit
    assert set( k for k in fit if not isinstance(fit[k], dict) ) == {'b', 'Xi', 'y'}
    back = _SPM._from_dict( d )
    assert back == t
    assert np.allclose( back.fit.e, t.fit.e ) and np.allclose( back.fit.sse, t.fit.sse )
    fit['e'] = t.fit.e
    assert _SPM._from_dict( d ) == t
