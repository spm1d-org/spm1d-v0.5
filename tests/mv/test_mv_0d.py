'''
Multivariate procedures for 0D data.
'''

import numpy as np
import pytest

import spm1d
from spm1d.exceptions import SPM1DUserWarning
from spm1d.exceptions import SPM1DError

v4 = pytest.importorskip('spm1d_v4')


def _rng(seed=0):
    return np.random.default_rng(seed)


def _same(a, b):
    ia, ib = a.inference(0.05), b.inference(0.05)
    assert np.isclose( float(a.z), float(b.z) ), (a.z, b.z)
    assert np.allclose( np.asarray(a.df, dtype=float),
                        np.asarray(b.df, dtype=float) ), (a.df, b.df)
    assert np.isclose( float(ia.p), float(ib.p) ), (ia.p, ib.p)
    assert bool(ia.h0reject) == bool(ib.h0reject)


@pytest.mark.parametrize('seed', range(5))
def test_hotellings_matches_v04(seed):
    rng = _rng(seed)
    y   = rng.normal(size=(12, 3)) + 0.3
    _same( spm1d.stats.hotellings(y), v4.stats.hotellings(y) )


@pytest.mark.parametrize('seed', range(5))
def test_hotellings2_matches_v04(seed):
    rng = _rng(seed)
    y0  = rng.normal(size=(10, 3))
    y1  = rng.normal(size=(13, 3)) + 0.4
    _same( spm1d.stats.hotellings2(y0, y1), v4.stats.hotellings2(y0, y1) )


@pytest.mark.parametrize('seed', range(5))
def test_hotellings_paired_matches_v04(seed):
    rng = _rng(seed)
    y0  = rng.normal(size=(9, 4))
    y1  = rng.normal(size=(9, 4)) + 0.5
    _same( spm1d.stats.hotellings_paired(y0, y1),
           v4.stats.hotellings_paired(y0, y1) )


def _same_wilks(a, b, df_x2):
    '''Wilks' chi-square agrees with v0.4.'''
    assert a.STAT == 'F'
    assert np.isclose( float(a.fit.wilks_x2), float(b.z) ), (a.fit.wilks_x2, b.z)
    assert tuple( int(v) for v in b.df ) == df_x2
    assert a.z > 0
    ia, ib = a.inference(0.05), b.inference(0.05)
    assert np.isclose( float(ia.p), float(ib.p), rtol=0.3 )     # two approximations of one lambda


@pytest.mark.parametrize('seed', range(5))
def test_manova1_matches_v04(seed):
    rng = _rng(seed)
    y   = rng.normal(size=(30, 3)); y[:10] += 0.6
    A   = np.array([0]*10 + [1]*10 + [2]*10)
    a   = spm1d.stats.manova1(y, A)
    _same_wilks( a, v4.stats.manova1(y, A), (1, 6) )
    assert a.df[0] == 6                                          # I * (k - 1)


@pytest.mark.parametrize('seed', range(5))
def test_cca_matches_v04(seed):
    rng = _rng(seed)
    x   = np.arange(20.0)
    y   = rng.normal(size=(20, 3)); y[:, 0] += 0.1 * x
    a   = spm1d.stats.cca(y, x)
    _same_wilks( a, v4.stats.cca(y, x), (1, 3) )
    r2  = 1.0 - float( a.fit.wilks )
    assert np.isclose( float(a.z), r2 / (1 - r2) * (20 - 1 - 3) / 3 )
    assert tuple( a.df ) == (3, 16)


def test_they_are_exported():
    for name in ('hotellings', 'hotellings_paired', 'hotellings2',
                 'manova1', 'cca'):
        assert callable( getattr(spm1d.stats, name) )


def test_stat_and_dimensionality():
    rng = _rng(1)
    assert spm1d.stats.hotellings( rng.normal(size=(12, 3)) ).STAT == 'T2'
    A = np.array([0]*10 + [1]*10)
    with pytest.warns( SPM1DUserWarning, match='hotellings2' ):
        assert spm1d.stats.manova1( rng.normal(size=(20, 3)), A ).STAT == 'F'
    assert spm1d.stats.cca( rng.normal(size=(20, 3)), np.arange(20.0) ).STAT == 'F'


def test_a_real_effect_is_detected():
    rng = _rng(2)
    y   = rng.normal(size=(15, 3)) + 1.5
    assert spm1d.stats.hotellings(y).inference(0.05).h0reject


def test_1d_is_supported_and_lives_in_its_own_file():
    rng = _rng(3)
    spm = spm1d.stats.hotellings( rng.normal(size=(12, 21, 3)) )
    assert spm.dim == 1


@pytest.mark.parametrize('bad,fragment', [
    (np.zeros(12),        'multivariate'),   # 1D array
    (np.zeros((12, 1)),   'two vector'),     # I = 1
])
def test_malformed_input_is_refused_readably(bad, fragment):
    with pytest.raises(SPM1DError) as e:
        spm1d.stats.hotellings( bad )
    assert fragment in str(e.value).lower()


def test_degenerate_covariance_is_refused_readably():
    from spm1d.exceptions import SPM1DZeroVarianceError

    y = np.random.randn(12, 3)
    y[:, 2] = y[:, 1]                       # exactly collinear, but nothing constant
    spm = spm1d.stats.hotellings( y )
    assert not np.isfinite( spm.z )
    with pytest.raises(SPM1DError, match='not finite'):
        spm.inference( 0.05 )

    spm = spm1d.stats.hotellings( np.zeros((12, 3)) )
    assert not np.isfinite( spm.z )
    with pytest.raises(SPM1DZeroVarianceError):
        spm.inference( 0.05 )


def test_observation_count_is_checked_against_the_design():
    from spm1d.stats._glm.design.designs_mv import HOTELLINGS
    with pytest.raises(SPM1DError, match='observations'):
        HOTELLINGS(12).validate( np.random.randn(4, 3) )


def test_singular_covariance_is_refused_before_it_is_inverted():
    with pytest.raises(SPM1DError, match='residual degrees of freedom'):
        spm1d.stats.hotellings( np.random.randn(3, 3) )


def test_paired_shapes_must_agree():
    with pytest.raises(SPM1DError, match='same shape'):
        spm1d.stats.hotellings_paired( np.random.randn(9, 3),
                                       np.random.randn(8, 3) )


def test_cov_model_other_than_iid_is_refused_with_a_reason():
    rng = _rng(4)
    y0, y1 = rng.normal(size=(10, 3)), rng.normal(size=(10, 3))
    with pytest.raises(SPM1DError) as e:
        spm1d.stats.hotellings2(y0, y1, cov_model='unstructured')
    assert 'not implemented' in str(e.value).lower()


def test_lists_are_coerced_like_everywhere_else():
    rng = _rng(6)
    y   = rng.normal(size=(12, 3))
    a   = spm1d.stats.hotellings(y)
    b   = spm1d.stats.hotellings(y.tolist())
    assert np.isclose( float(a.z), float(b.z) )
