'''
Rank cutoff of the stratum projector.
'''

import numpy as np
import pytest
import rft1d
import spm1d
from spm1d.stats._glm.design.designs import _Design


Q = 101


def _anova2rm(nsubj=8, nA=2, nB=3, fwhm=20.0, seed=0):
    np.random.seed(seed)
    A = np.tile( np.repeat(np.arange(nA), nB), nsubj )
    B = np.tile( np.arange(nB), nA * nsubj )
    S = np.repeat( np.arange(nsubj), nA * nB )
    y = rft1d.randn1d( S.size, Q, fwhm, pad=True )
    return y, A, B, S


def _projector_blocks(spmlist):
    '''Every column set _proj is asked for while the SPMs are built.'''
    seen = []
    orig = _Design._proj
    def patched(self, cols):
        seen.append( np.asarray(self.X, dtype=float)[:, cols] )
        return orig(self, cols)
    _Design._proj = patched
    try:
        spmlist()
    finally:
        _Design._proj = orig
    return seen


def test_the_cutoff_is_explicit():
    assert _Design._RANK_TOL == pytest.approx(1.0e-07), \
        'the projector cutoff must match la.orth, GLM._RCOND and GLMFit._RANK_TOL'
    src = _Design._proj.__doc__ or ''
    assert 'pinv' not in _Design._proj.__code__.co_names, \
        '_proj must not call pinv;  build the projector from an orthonormal basis'


def test_the_null_directions_sit_below_the_default_cutoff():
    y, A, B, S = _anova2rm()
    blocks = _projector_blocks( lambda: spm1d.stats.anova2rm(y, A, B, S) )
    assert len(blocks) > 0
    margins = []
    for X in blocks:
        s   = np.linalg.svd(X, compute_uv=False)
        rel = s / s.max()
        nul = rel[ (rel > 0) & (rel < 1e-6) ]
        if nul.size:
            margins.append( max(X.shape) * np.finfo(float).eps / nul.max() )
    assert margins, 'expected rank-deficient projector blocks in a saturated design'
    assert min(margins) < 1e4, \
        ('the null directions are no longer near the default cutoff;  if this '
         'is a real improvement the docstring in _proj needs updating')


def test_letting_the_floor_in_moves_the_fwhm():
    y, A, B, S = _anova2rm()
    good = [float(f._sm.fwhm)  for f in spm1d.stats.anova2rm(y, A, B, S)]

    orig = _Design._proj
    def floored(self, cols):
        X = np.asarray(self.X, dtype=float)[:, cols]
        return X @ np.linalg.pinv( X, rcond=1e-17 )
    _Design._proj = floored
    try:
        bad = [float(f._sm.fwhm)  for f in spm1d.stats.anova2rm(y, A, B, S)]
    finally:
        _Design._proj = orig

    moved = max( abs(a - b)  for a, b in zip(good, bad) )
    assert moved > 1e-5, \
        ('admitting the rounding floor no longer changes the FWHM;  either the '
         'stratum no longer comes from these projectors, or this test has '
         'stopped exercising the failure it was written for')


def test_the_projector_is_a_projector():
    y, A, B, S = _anova2rm()
    blocks = _projector_blocks( lambda: spm1d.stats.anova2rm(y, A, B, S) )
    for X in blocks:
        d = _Design.__new__(_Design)
        d.X = X
        P = _Design._proj(d, list(range(X.shape[1])))
        assert P == pytest.approx(P.T, abs=1e-12)
        assert P @ P == pytest.approx(P, abs=1e-12)
        s = np.linalg.svd(X, compute_uv=False)
        r = int( (s > s.max() * _Design._RANK_TOL).sum() )
        assert np.trace(P) == pytest.approx(r, abs=1e-9)
