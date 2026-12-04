'''
Small user-facing fixes.
'''
import numpy as np
import pytest
import spm1d
from spm1d.exceptions import SPM1DError


@pytest.fixture(scope='module')
def rng():
    return np.random.default_rng( 0 )


def test_df_are_plain_numbers(rng):
    t = spm1d.stats.ttest2( rng.standard_normal( 8 ), rng.standard_normal( 12 ), cov_model='unstructured' )
    assert all( type(v) in (int, float) for v in t.df ) and type( t._df0[1] ) is int
    assert '(1, 18)' in repr( t )
    M = spm1d.stats.manova1( rng.standard_normal( (18, 3) ), np.repeat( [0, 1, 2], 6 ) )
    assert M.df == (6, 26.0) and type( M.df[0] ) is int
    assert 'df      : (6, 26)' in repr( M )


def test_ttest_paired_knows_its_name(rng):
    y0, y1 = rng.standard_normal( (10, 21) ), rng.standard_normal( (10, 21) )
    tp = spm1d.stats.ttest_paired( y0, y1 )
    assert tp.fn_name == 'ttest_paired'
    assert np.allclose( tp.z, spm1d.stats.ttest( y0 - y1 ).z )
    ti = tp.inference( 0.05, method='perm', nperm=200 )           # the recorded arguments reach the permuter
    assert ti.fn_name == 'ttest_paired'


def test_formula_and_rm_lists_have_reprs(rng):
    y, A, B, x = rng.standard_normal( 20 ), np.repeat( [0, 1], 10 ), np.tile( [0, 1, 2, 3], 5 ), rng.standard_normal( 20 )
    FF = spm1d.stats.formula( 'y ~ A + B + x', dict( y=y, A=A, B=B, x=x ), cov_model='iid' )
    assert 'nfactors : 2' in repr( FF )
    S  = np.tile( range( 4 ), 6 )
    RM = spm1d.stats.anova2rm( rng.standard_normal( 24 ), np.repeat( [0, 1], 12 ), np.tile( np.repeat( [0, 1, 2], 4 ), 2 ), S, cov_model='iid' )
    assert RM.nfactors == 2 and 'nfactors : 2' in repr( RM )


def test_nfactors_excludes_the_subject_factor_in_every_rm_design(rng):
    def within(nlevels, nsubj):                                     # every subject in every cell
        cells = np.array( np.meshgrid( *[range( k ) for k in nlevels], indexing='ij' ) ).reshape( len( nlevels ), -1 ).T
        F     = np.vstack( [cells] * nsubj )
        S     = np.repeat( np.arange( nsubj ), len( cells ) )
        return rng.standard_normal( len( S ) ), F, S
    y, F, S = within( (3,), 8 )
    assert spm1d.stats.anova1rm( y, F[:, 0], S ).design.nfactors == 1
    y, F, S = within( (2, 3), 8 )
    assert spm1d.stats.anova2rm( y, F[:, 0], F[:, 1], S, cov_model='iid' ).nfactors == 2
    y, F, S = within( (2, 2, 2), 6 )
    assert spm1d.stats.anova3rm( y, F[:, 0], F[:, 1], F[:, 2], S, cov_model='iid' ).nfactors == 3
    A    = np.repeat( [0, 1], 6 )                                   # 12 subjects, two groups;  B, C within
    rows = np.array( [ (a, s, b, c)  for s, a in enumerate( A )  for b in range( 2 )  for c in range( 2 ) ] )
    y    = rng.standard_normal( len( rows ) )
    a, s, b, c = rows.T
    assert spm1d.stats.anova2onerm( y, a, b, s, cov_model='iid' ).nfactors == 2
    assert spm1d.stats.anova3onerm( y, a, b, c, s, cov_model='iid' ).nfactors == 3
    assert spm1d.stats.anova3tworm( y, a, b, c, s, cov_model='iid' ).nfactors == 3
    assert spm1d.stats.formula( 'y ~ A * B', dict( y=y, A=a, B=b, S=s ), subject='S' ).nfactors == 2   # routed to anova2onerm


def test_permutation_counts_are_printed_honestly(rng):
    y = rng.standard_normal( (8, 21) )
    ti = spm1d.stats.ttest( y ).inference( 0.05, method='perm', nperm=-1 )
    assert 'nperm        : all (128)' in repr( ti ) and ti._iresults.extras['nuperm'] == 128
    big = spm1d.stats.ttest2( rng.standard_normal( (30, 21) ), rng.standard_normal( (30, 21) ), cov_model='iid' ).inference( 0.05, method='perm', nperm=50 )
    assert big._iresults.extras['nuperm'] > 10**16                   # not capped at 1e9
    assert 'E+' in [ l for l in repr( big ).splitlines() if 'nuperm' in l ][0]


def test_glm_refuses_what_it_cannot_do(rng):
    y, A, x = rng.standard_normal( 20 ), np.repeat( [0, 1], 10 ), rng.standard_normal( 20 )
    X = np.column_stack( [np.ones( 20 ), A, x] )
    with pytest.raises( SPM1DError, match='has no keyword argument' ):
        spm1d.stats.glm( y, X, [0, 1, 0], cov_model='unstructured' )
    with pytest.raises( SPM1DError, match='transpose' ):
        spm1d.stats.glm( y, X, np.array( [[0, 1, 0], [0, 0, 1]] ) )
    with pytest.raises( SPM1DError, match='entry per column' ):
        spm1d.stats.glm( y, X, [0, 1] )
    assert spm1d.stats.glm( y, X, np.array( [[0, 1, 0], [0, 0, 1]] ).T ).df == (2, 17)


def test_util_val_is_importable_with_the_package():
    assert hasattr( spm1d.util, '_val' ) and callable( spm1d.util._val.FPRValidator )


def test_interp_accepts_continua_of_unequal_length(rng):
    from spm1d.exceptions import SPM1DDeprecationWarning
    Y = [rng.random(51), rng.random(87), rng.random(68)]
    with pytest.warns( SPM1DDeprecationWarning ):
        y = spm1d.util.interp( Y, Q=101 )
    assert y.shape == (3, 101)
    with pytest.warns( SPM1DDeprecationWarning ):
        assert spm1d.util.interp( rng.random( (5, 30) ), Q=11 ).shape == (5, 11)
    with pytest.warns( SPM1DDeprecationWarning ):
        assert spm1d.util.interp( rng.random( 30 ), Q=11 ).shape == (11,)


def test_load_refuses_a_file_that_is_not_hdf5(tmp_path):
    from spm1d.exceptions import SPM1DFileError
    fpath = tmp_path / 'not_hdf5.h5'
    fpath.write_text( 'not an HDF5 file' )
    with pytest.raises( SPM1DFileError, match='could not be opened as an HDF5 file' ):
        spm1d.io.load( str(fpath) )


def test_formula_attribute_only_on_formula_results(rng):
    from spm1d.exceptions import SPM1DAttributeError
    y, A = rng.standard_normal( (12, 101) ), np.array( [0]*4 + [1]*4 + [2]*4 )
    F = spm1d.stats.formula( 'y ~ A', dict( y=y, A=A ) )
    assert F.formula == 'y ~ A'
    assert F.inference( 0.05 ).formula == 'y ~ A'
    t = spm1d.stats.ttest2( y[A==0], y[A==1] )
    with pytest.raises( SPM1DAttributeError ):
        t.formula
    assert not hasattr( t, 'formula' )
