'''
The multivariate GLM engine against direct formulas.
'''

import numpy as np
import pytest

import spm1d
from spm1d.stats._mv._engine import MVGLM


def _direct(Y, X, Crows):
    '''H, E and the statistics from textbook formulas at one node.'''
    B   = np.linalg.pinv( X ) @ Y
    R   = Y - X @ B
    E   = R.T @ R
    CB  = Crows @ B
    M   = Crows @ np.linalg.pinv( X.T @ X ) @ Crows.T
    H   = CB.T @ np.linalg.inv( M ) @ CB
    lam = np.sort( np.linalg.eigvals( np.linalg.inv(E) @ H ).real )[::-1]
    return dict( H=H, E=E, lam=lam,
                 wilks=np.linalg.det(E) / np.linalg.det(E + H),
                 pillai=np.trace( H @ np.linalg.inv(E + H) ),
                 hl=np.trace( H @ np.linalg.inv(E) ),
                 roy=lam[0] )


@pytest.fixture
def oneway():
    r = np.random.default_rng( 0 )
    A = np.repeat( [0, 1, 2], [7, 8, 9] )
    X = np.zeros( (24, 3) );  X[np.arange(24), A] = 1
    C = np.array( [[1, 0], [-1, 1], [0, -1.0]] )          # (r, c):  spm1d's column convention
    return r, X, C


def test_the_four_statistics_match_direct_formulas(oneway):
    r, X, C = oneway
    Y   = r.standard_normal( (24, 3) )
    out = MVGLM( X ).test( Y, C )
    ref = _direct( Y, X, C.T )
    assert np.allclose( out['H'], ref['H'] ) and np.allclose( out['E'], ref['E'] )
    assert np.allclose( out['lam'], ref['lam'] )
    assert np.isclose( out['wilks'], ref['wilks'] )
    assert np.isclose( out['pillai'], ref['pillai'] )
    assert np.isclose( out['hotelling_lawley'], ref['hl'] )
    assert np.isclose( out['roy'], ref['roy'] )
    assert out['T2'] is None                               # a two-column contrast has no T2
    assert out['c'] == 2 and out['df_e'] == 21


def test_batched_nodes_equal_a_node_by_node_loop(oneway):
    r, X, C = oneway
    Y   = r.standard_normal( (24, 51, 3) )
    out = MVGLM( X ).test( Y, C )
    for q in range( 51 ):
        ref = _direct( Y[:, q, :], X, C.T )
        assert np.allclose( out['lam'][q], ref['lam'] )
        assert np.isclose( out['wilks'][q], ref['wilks'] )
    assert out['e'].shape == Y.shape
    assert np.allclose( out['e'], Y - np.einsum('jr,qri->jqi', X, out['B']) )


def test_t2_is_df_e_times_the_single_eigenvalue():
    r  = np.random.default_rng( 1 )
    Y0, Y1 = r.standard_normal( (8, 3) ), r.standard_normal( (12, 3) )
    X  = np.zeros( (20, 2) );  X[:8, 0] = 1;  X[8:, 1] = 1
    out = MVGLM( X ).test( np.vstack([Y0, Y1]), [1, -1] )
    d   = Y1.mean(axis=0) - Y0.mean(axis=0)
    W   = ( 7 * np.cov(Y0.T) + 11 * np.cov(Y1.T) ) / 18
    T2  = (8 * 12 / 20) * d @ np.linalg.inv( W ) @ d
    assert np.isclose( out['T2'], T2 )
    assert np.isclose( out['T2'], out['df_e'] * out['lam'][0] )


def test_bartletts_constant_is_the_one_way_manova_one(oneway):
    r, X, C = oneway
    Y   = r.standard_normal( (24, 3) )
    out = MVGLM( X ).test( Y, C )
    N, I, k = 24, 3, 3
    assert np.isclose( out['wilks_x2'], -(N - 1 - 0.5 * (I + k)) * np.log( out['wilks'] ) )


def test_cca_with_one_predictor_is_the_regression_contrast():
    r   = np.random.default_rng( 2 )
    x   = r.standard_normal( 20 )
    Y   = r.standard_normal( (20, 3) )
    X   = np.column_stack( [np.ones(20), x] )
    out = MVGLM( X ).test( Y, [0, 1] )
    r2  = out['lam'][0] / (1 + out['lam'][0])
    Yc  = Y - Y.mean(axis=0);  xc = x - x.mean()
    r2_direct = (xc @ Yc) @ np.linalg.inv( Yc.T @ Yc ) @ (Yc.T @ xc) / (xc @ xc)
    assert np.isclose( r2, r2_direct )
    assert np.isclose( out['wilks'], 1 - r2 )


def test_a_constant_component_gives_nan_not_an_error():
    r   = np.random.default_rng( 3 )
    Y   = r.standard_normal( (12, 51, 3) )
    Y[:, 10, 2] = 1.0                                       # constant at one node
    out = MVGLM( np.ones((12, 1)) ).test( Y, [1] )
    assert np.isnan( out['T2'][10] ) and np.isfinite( out['T2'][11] )


def test_the_contrast_convention_is_checked():
    X = np.zeros( (24, 3) );  X[np.arange(24), np.repeat([0, 1, 2], 8)] = 1
    with pytest.raises(ValueError, match='rows'):
        MVGLM( X ).test( np.zeros((24, 2)), np.ones((2, 3)) )


def test_a_two_way_manova_runs_through_the_engine():
    from spm1d.stats._glm.design import from_name
    d   = from_name( 'anova2', nlevels=(2, 3), n=6 )
    Y   = np.random.default_rng( 4 ).standard_normal( (d.J, 3) )
    g   = MVGLM( d.X )
    for C in d.get_contrast_matrices():
        out = g.test( Y, C )
        assert 0 < out['wilks'] <= 1 and np.isfinite( out['wilks_x2'] )


def test_the_procedures_expose_the_engine_output():
    r  = np.random.default_rng( 5 )
    y  = r.standard_normal( (24, 101, 3) )
    A  = np.repeat( [0, 1, 2], 8 )
    spm = spm1d.stats.manova1( y, A )
    assert spm.fit.H.shape == (101, 3, 3) and spm.fit.E.shape == (101, 3, 3)
    assert spm.fit.eigenvalues.shape == (101, 3)
    assert np.allclose( spm.fit.wilks_x2, -(24 - 1 - 0.5 * (3 + 3)) * np.log( spm.fit.wilks ) )
    ls = spm.fit.wilks ** 0.5
    assert np.allclose( spm.z, (1 - ls) / ls * 38.0 / 6.0 )
    assert tuple( spm.df ) == (6, 38.0)
    assert spm.fit.pillai.shape == (101,)
