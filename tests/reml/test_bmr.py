'''
Bayesian model reduction and the ReML positive-semi-definiteness guard.
'''

import numpy as np
import pytest

from spm1d.stats._glm.bmr import log_evidence_reduce, reduce_components
from spm1d.stats._glm.reml import _reml, _psd_guard_trips
from spm1d.stats._glm.design.designs import ANOVA1RM, ANOVA2RM, ANOVA1, ANOVA2, TTEST2
from spm1d._la import rank


def _yy(d, seed):
    '''The YY that fit._estimate_var would hand ReML, for one 0D dataset.'''
    X    = d.X
    J    = d.J
    y    = np.random.default_rng(seed).standard_normal(J)
    trRV = J - rank(X)
    e    = y - X @ (np.linalg.pinv(X) @ y)
    Ym   = np.array([y]).T * np.sqrt( trRV / (e**2).sum() )
    return Ym @ Ym.T


def _anova1rm(k=3, n=10):
    A = np.array(sum([[i]*n  for i in range(k)], []))
    S = np.array(sum([list(range(n))]*k, []))
    return ANOVA1RM(A, S)


def _anova2rm(n=8):
    A = np.array(([0]*2 + [1]*2) * n)
    B = np.array(([0,1]*2) * n)
    S = np.array(sum([[i]*4  for i in range(n)], []))
    return ANOVA2RM(A, B, S)


def test_null_reduction_is_the_identity():
    m      = 4
    pC     = np.diag([4.0]*m)
    hE     = np.zeros(m)
    qC     = np.diag([0.25, 0.25, 0.25, 4.0])
    qE     = np.array([2.0, -1.0, 0.5, 0.01])
    F,sE,sC = log_evidence_reduce(qE, qC, hE, pC, hE, pC)
    assert abs(F) < 1e-6
    assert np.abs(sE - qE).max() < 1e-6
    assert np.abs(sC - qC).max() < 1e-6


def test_dropping_an_informed_parameter_costs_evidence():
    m      = 4
    pC     = np.diag([4.0]*m)
    hE     = np.zeros(m)
    qC     = np.diag([0.25, 0.25, 0.25, 4.0])
    qE     = np.array([2.0, -1.0, 0.5, 0.01])
    rC     = pC.copy();  rC[0,:] = 0;  rC[:,0] = 0
    F,sE,_ = log_evidence_reduce(qE, qC, hE, pC, hE, rC)
    assert F < -1
    assert sE[0] == pytest.approx(hE[0], abs=1e-6)
    assert np.abs(sE[1:] - qE[1:]).max() < 1e-6      # the rest is untouched


def test_dropping_an_uninformed_parameter_is_free_but_not_bought():
    m      = 4
    pC     = np.diag([4.0]*m)
    hE     = np.zeros(m)
    qC     = np.diag([0.25, 0.25, 0.25, 4.0])
    qE     = np.array([2.0, -1.0, 0.5, 0.0])
    rC     = pC.copy();  rC[3,:] = 0;  rC[:,3] = 0
    F,_,_  = log_evidence_reduce(qE, qC, hE, pC, hE, rC)
    assert abs(F) < 1e-6
    assert reduce_components(qE, np.linalg.inv(qC), hE, np.linalg.inv(pC)) == [0,1,2,3]


def test_a_parameter_the_data_pin_at_zero_is_dropped():
    m      = 4
    pC     = np.diag([4.0]*m)
    hE     = np.zeros(m)
    qC     = np.diag([0.25, 0.25, 0.25, 0.01])
    qE     = np.array([2.0, -1.0, 0.5, 0.0])
    rC     = pC.copy();  rC[3,:] = 0;  rC[:,3] = 0
    F,_,_  = log_evidence_reduce(qE, qC, hE, pC, hE, rC)
    assert F > 2
    assert reduce_components(qE, np.linalg.inv(qC), hE, np.linalg.inv(pC)) == [0,1,2]


def test_guard_does_not_trip_on_between_subject_designs():
    n  = 10
    A3 = np.array(sum([[i]*n  for i in range(3)], []))
    AA = np.array([0]*20 + [1]*20)
    BB = np.array(([0]*10 + [1]*10) * 2)
    for name, d in [('anova1', ANOVA1(A3)), ('anova2', ANOVA2(AA,BB)),
                    ('ttest2', TTEST2(10,10))]:
        QQ = np.asarray( d.get_variance_model() )
        for seed in range(5):
            V,h,Ph = _reml( _yy(d,seed), d.X, QQ, psd_guard=False )
            assert not _psd_guard_trips(V, Ph, 4.0), (name, seed)


def test_guard_is_a_noop_on_rm_designs():
    for name, d in [('anova1rm 3x10', _anova1rm()), ('anova1rm 2x10', _anova1rm(k=2)),
                    ('anova1rm 4x12', _anova1rm(k=4, n=12))]:
        QQ = np.asarray( d.get_variance_model() )
        q  = len(QQ)
        for seed in range(5):
            YY       = _yy(d, seed)
            V0,h0,P0 = _reml(YY, d.X, QQ, psd_guard=False)
            assert _psd_guard_trips(V0, P0, 4.0), (name, seed)
            keep     = reduce_components(h0, P0, np.zeros(q), np.exp(-32)*np.eye(q))
            assert keep == list(range(q)), (name, seed, keep)
            V1,h1    = _reml(YY, d.X, QQ, psd_guard=True)[:2]
            assert np.array_equal(V0, V1), (name, seed)
            assert np.array_equal(h0, h1), (name, seed)


def test_guard_leaves_the_public_signature_alone():
    from spm1d.stats._glm.reml import reml
    d      = _anova1rm()
    QQ     = np.asarray( d.get_variance_model() )
    out    = reml( _yy(d,0), d.X, QQ )
    assert len(out) == 2
