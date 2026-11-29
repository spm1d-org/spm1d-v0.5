'''
HDF5 round trips for multivariate results and multi-effect lists.
'''

import numpy as np
import pytest
import spm1d
from spm1d._results.lists import SPMList, SPMiList


@pytest.fixture(scope='module')
def data():
    rng = np.random.default_rng( 0 )
    J, Q, I = 12, 101, 3
    return dict(
        y0 = rng.standard_normal( (J, I) ) + 3.0 * np.repeat( [0, 1, 2], 4 )[:, None] + 2.0,          # group and mean effects:  posthoc() needs a rejected omnibus test
        y1 = rng.standard_normal( (J, Q, I) ) + 3.0 * np.repeat( [0, 1], 6 )[:, None, None],
        A  = np.repeat( [0, 1, 2], 4 ),
        B  = np.tile( [0, 1], 6 ),
        x  = rng.standard_normal( J ),
    )


def _procedures(d, y):
    A, B, x = d['A'], d['B'], d['x']
    return {
        'hotellings'        : lambda: spm1d.stats.hotellings( y ),
        'hotellings_paired' : lambda: spm1d.stats.hotellings_paired( y[:6], y[6:] ),
        'hotellings2'       : lambda: spm1d.stats.hotellings2( y[:6], y[6:] ),
        'cca'               : lambda: spm1d.stats.cca( y, x ),
        'manova1'           : lambda: spm1d.stats.manova1( y, A ),
        'manova2'           : lambda: spm1d.stats.manova2( y, A, B ),
        'mancova'           : lambda: spm1d.stats.mancova( y, B, x ),
        'formula'           : lambda: spm1d.stats.formula( 'y ~ A + x', dict(y=y, A=A, x=x), multivariate=True ),
    }


def _equal(a, b):
    if isinstance( a, list ):
        return (type(a) is type(b)) and (len(a) == len(b)) and all( p == q for p, q in zip(a, b) ) \
               and (a.effect_labels == b.effect_labels)
    return (type(a) is type(b)) and (a == b)


def _roundtrip(obj, tmp_path):
    fpath = tmp_path / 'result.h5'
    spm1d.io.save( fpath, obj )
    back  = spm1d.io.load( fpath )
    assert _equal( back, obj ), type(obj).__name__
    return back


@pytest.mark.parametrize( 'dim', [0, 1] )
@pytest.mark.parametrize( 'inference', [False, True] )
@pytest.mark.parametrize( 'name', ['hotellings', 'hotellings_paired', 'hotellings2', 'cca',
                                   'manova1', 'manova2', 'mancova', 'formula'] )
def test_multivariate_round_trip(data, tmp_path, name, dim, inference):
    y   = data['y1'] if dim else data['y0']
    obj = _procedures( data, y )[ name ]()
    if inference:
        obj = obj.inference( 0.05 )
    back = _roundtrip( obj, tmp_path )
    first = back[0] if isinstance(back, list) else back
    assert first.dim == dim
    assert first.fit.wilks is not None            # the engine's result survives
    if inference:
        a = (back[0] if isinstance(back, list) else back)
        b = (obj[0]  if isinstance(obj,  list) else obj)
        assert a.zc == pytest.approx( b.zc )
        if dim == 0:
            assert a.p == pytest.approx( b.p )
        else:
            assert a.p_zmax == pytest.approx( b.p_zmax )
            if b.p_cluster is None:
                assert a.p_cluster is None
            else:
                assert list( a.p_cluster ) == pytest.approx( list( b.p_cluster ) )


def test_stored_none_df_comes_back_as_none(data, tmp_path):
    T    = spm1d.stats.hotellings( data['y0'] )
    assert T.design.df0 == (None, 11)
    back = _roundtrip( T, tmp_path )
    assert back.design.df0 == (None, 11)


def test_univariate_lists_round_trip(data, tmp_path):
    y  = data['y0'][:, 0]
    FF = spm1d.stats.anova2( y, data['A'], data['B'], cov_model='iid' )
    FF.set_effect_labels( ['a', 'b', 'ab'] )
    back = _roundtrip( FF, tmp_path )
    assert isinstance( back, SPMList ) and not isinstance( back, SPMiList )
    assert back.effect_labels == ('a', 'b', 'ab')
    backi = _roundtrip( FF.inference( 0.05 ), tmp_path )
    assert isinstance( backi, SPMiList )
    assert backi.fn_name == 'anova2'


def test_posthoc_works_on_a_loaded_result(data, tmp_path):
    FFi  = spm1d.stats.manova2( data['y0'], data['A'], data['B'] ).inference( 0.05 )
    back = _roundtrip( FFi, tmp_path )
    assert [f._teststat.ind for f in back] == [0, 1, 2]
    ph0  = FFi.posthoc( 'A' )
    ph1  = back.posthoc( 'A' )
    assert [p.z for p in ph1] == pytest.approx( [p.z for p in ph0] )
    Ti   = spm1d.stats.hotellings2( data['y1'][:6], data['y1'][6:] ).inference( 0.05 )
    back = _roundtrip( Ti, tmp_path )
    assert len( back.posthoc() ) == 3
    assert np.allclose( back.fit.discriminant, Ti.fit.discriminant )


def test_1d_smoothness_is_re_estimated_with_the_stored_method(data, tmp_path):
    T    = spm1d.stats.hotellings( data['y1'] )
    back = _roundtrip( T, tmp_path )
    assert back._fwhm_method == T._fwhm_method == 'taylor2008'
    assert back.fwhm == pytest.approx( T.fwhm )


def test_post_hoc_lists_are_refused_with_a_clear_message(data, tmp_path):
    ph = spm1d.stats.hotellings( data['y0'] ).inference( 0.05 ).posthoc()
    with pytest.raises( ValueError, match='SPM lists' ):
        spm1d.io.save( tmp_path / 'ph.h5', ph )


def test_dictionary_form_of_a_list_matches_the_file(data, tmp_path):
    FF   = spm1d.stats.manova2( data['y0'], data['A'], data['B'] )
    d    = FF._to_dict()
    assert d['class'] == 'SPMList' and d['n'] == 3 and 'spm2' in d
    back = SPMList._from_dict( d )
    assert _equal( back, FF )
