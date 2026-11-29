'''
The estimability check does not depend on covariate units.
'''

import numpy as np
import pytest

import spm1d
from spm1d.exceptions import SPM1DError


J = 20


def _y():
    return np.random.RandomState(0).randn(J)


def _truth(y):
    '''Slope t for the centred covariate.'''
    return float( spm1d.stats.regress(y, np.arange(J) - (J - 1) / 2.0).z )


def test_a_well_scaled_covariate_is_unaffected():
    y = _y()
    t = _truth(y)
    for offset in (0.0, 1e1, 1e2, 1e3):
        x = offset + np.arange(J, dtype=float)
        assert float( spm1d.stats.regress(y, x).z ) == pytest.approx(t, abs=1e-9), \
            'the fix must not disturb a covariate that was never at risk'


def _raw_design(x):
    '''Uncentred design [x, 1].'''
    X = np.ones((x.size, 2))
    X[:, 0] = x
    return X


@pytest.mark.parametrize('p', [4, 5, 6, 7, 8, 9, 12, 15])
def test_regress_is_correct_at_every_plausible_offset(p):
    y = _y()
    x = 10.0 ** p + np.arange(J, dtype=float)
    assert float( spm1d.stats.regress(y, x).z ) == pytest.approx(_truth(y), abs=1e-9)


@pytest.mark.parametrize('p', [8, 9, 12])
def test_a_raw_user_design_is_refused_not_answered_wrongly(p):
    y = _y()
    x = 10.0 ** p + np.arange(J, dtype=float)
    with pytest.raises(SPM1DError):
        spm1d.stats.glm(y, _raw_design(x), np.array([1.0, 0.0]))


@pytest.mark.parametrize('p', [0, 4, 7])
def test_a_raw_user_design_still_works_where_it_can(p):
    y = _y()
    x = 10.0 ** p + np.arange(J, dtype=float)
    z = spm1d.stats.glm(y, _raw_design(x), np.array([1.0, 0.0])).z
    assert float( np.ravel(z)[0] ) == pytest.approx(_truth(y), abs=1e-9)


def test_the_message_says_what_to_do():
    y = _y()
    with pytest.raises(SPM1DError) as e:
        spm1d.stats.glm(y, _raw_design(1.7683e9 + np.arange(J, dtype=float)),
                        np.array([1.0, 0.0]))
    msg = str(e.value)
    assert 'center' in msg and 'mean()' in msg, \
        'the message must name the remedy, not only the diagnosis'


def test_centring_restores_the_answer_exactly():
    y = _y()
    t = _truth(y)
    for p in (4, 7, 9):
        x = 10.0 ** p + np.arange(J, dtype=float)
        assert float( spm1d.stats.regress(y, x - x.mean()).z ) == pytest.approx(t, abs=1e-9)


def test_the_residual_is_measured_in_normalised_coordinates():
    c    = np.array([1.0, 0.0])
    raw, nrmd = [], []
    for p in (5, 7, 9):
        x = 10.0 ** p + np.arange(J, dtype=float)
        X = np.ones((J, 2));  X[:, 0] = x
        _, sv, Vt = np.linalg.svd(X, full_matrices=False)
        rank = int( (sv > sv.max() * 1e-7).sum() )
        assert rank == 1, 'this fixture is meant to be rank truncated'
        P = np.linalg.pinv(X, rcond=1e-7) @ X
        raw.append( np.linalg.norm(P @ c - c) / np.linalg.norm(c) )
        nrm  = np.linalg.norm(X, axis=0)
        B    = Vt[:rank] / nrm
        Q, _ = np.linalg.qr( B.T )
        cn   = c / nrm
        nrmd.append( np.linalg.norm(cn - Q @ (Q.T @ cn)) / np.linalg.norm(cn) )
    assert raw[0] > raw[1] > raw[2], \
        'the raw residual is supposed to shrink as the design worsens'
    assert min(nrmd) > 0.1, \
        ('the normalized residual must stay large for a design the fit has '
         'truncated;  got %s' % nrmd)


def test_a_rank_deficient_design_still_estimates_its_own_contrasts():
    import rft1d
    np.random.seed(0)
    nsubj, nA, nB = 8, 2, 3
    A = np.tile( np.repeat(np.arange(nA), nB), nsubj )
    B = np.tile( np.arange(nB), nA * nsubj )
    S = np.repeat( np.arange(nsubj), nA * nB )
    y = rft1d.randn1d( S.size, 101, 20.0, pad=True )
    out = spm1d.stats.anova2rm(y, A, B, S)
    assert len(out) == 3
    for f in out:
        assert np.all( np.isfinite(f.z) )
