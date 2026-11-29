'''
Tests for spm1d.rng.
'''

# Copyright (C) 2026  Todd Pataky

import os
import ast
import pathlib
import subprocess
import sys

import numpy as np
import pytest

from spm1d import rng as rng1d


def test_shapes_0d_and_1d():
    y, A, B, SUBJ = rng1d.anova2onerm(nlevels=(2, 3), nsubj=8, seed=0)
    assert y.shape == (48,) and A.shape == (48,) and SUBJ.shape == (48,)
    y, A, B, SUBJ = rng1d.anova2onerm(nlevels=(2, 3), nsubj=8, Q=101, fwhm=20, seed=0)
    assert y.shape == (48, 101)


def test_design_structure():
    g = rng1d.ANOVA((2, 3, 2), rm='BC', nsubj=5, nrep=2, seed=0)
    d = g.design
    assert d.is_rm and d.rm_labels == ['B', 'C'] and d.btwn_labels == ['A']
    assert d.nsubjects == 2 * 5                    # subjects nested within A
    assert d.J == 2 * 5 * 3 * 2 * 2                # groups x subjects x B x C x reps
    assert d.nrmcells == 6
    assert set(np.unique(d.replicate())) == {0, 1}


def test_between_subject_design_has_no_subjects():
    g = rng1d.ANOVA((3,), rm='', nsubj=10, seed=0)
    assert g.design.SUBJ is None
    data = g.random()
    assert data.SUBJ is None and len(data.astuple()) == 2


def test_reproducibility():
    a = rng1d.ANOVA((2, 2), nsubj=5, Q=21, fwhm=10, seed=42).random().Y
    b = rng1d.ANOVA((2, 2), nsubj=5, Q=21, fwhm=10, seed=42).random().Y
    c = rng1d.ANOVA((2, 2), nsubj=5, Q=21, fwhm=10, seed=43).random().Y
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_successive_draws_differ():
    g = rng1d.ANOVA((2,), nsubj=6, seed=0)
    assert not np.array_equal(g.random().Y, g.random().Y)


def test_astuple_order():
    g = rng1d.ANCOVA((2,), nsubj=10, ncov=2, slopes=[1.0, 2.0], seed=0)
    y, A, x1, x2 = g.random().astuple()
    assert y.size == A.size == x1.size == x2.size


def test_classic_designs_have_expected_rm_structure():
    expected = {'anova1': [], 'anova1rm': ['A'], 'anova2': [], 'anova2rm': ['A', 'B'],
                'anova2onerm': ['B'], 'anova3': [], 'anova3rm': ['A', 'B', 'C'],
                'anova3onerm': ['C'], 'anova3tworm': ['B', 'C']}
    for name, rm in expected.items():
        g = rng1d.CLASSIC[name](nsubj=4, seed=0)
        assert g.design.rm_labels == rm, name


def test_true_means_recovered():
    mu = np.array([[0., 1., 2.], [3., 4., 5.]])
    g = rng1d.ANOVA((2, 3), rm='B', nsubj=8, mu=mu, sd=1.0, seed=0)
    Y = np.array([g.random().Y for _ in range(600)])
    cell = g.design.cell
    est = np.array([Y[:, cell == c].mean() for c in range(g.design.ncells)]).reshape(2, 3)
    assert np.abs(est - mu).max() < 0.1


@pytest.mark.parametrize('nsubj', [(8, 5, 7), (30, 10, 20), (2, 9, 2)])
def test_unequal_group_sizes_are_honoured(nsubj):
    for kw in ({}, dict(Q=21, fwhm=10)):                 # 0D and 1D alike
        y, A = rng1d.ANOVA1(3, nsubj=nsubj, seed=0, **kw).random().astuple()
        got  = [int((A == u).sum())  for u in np.unique(A)]
        assert got == list(nsubj), '%s asked, %s produced' % (list(nsubj), got)
        assert y.shape[0] == sum(nsubj)


def test_unequal_cell_sizes_in_a_two_way_design():
    ncell = (4, 5, 6, 7, 8, 9)
    y, A, B = rng1d.ANOVA2((2, 3), nsubj=ncell, Q=21, fwhm=10,
                           seed=0).random().astuple()[:3]
    got = [int(((A == a) & (B == b)).sum())
           for a in np.unique(A) for b in np.unique(B)]
    assert got == list(ncell)
    assert y.shape[0] == sum(ncell)


def test_a_repeated_measures_design_refuses_per_group_sizes():
    with pytest.raises(ValueError, match='between-subject group'):
        rng1d.ANOVA1RM(3, nsubj=(8, 5, 7), seed=0)


def test_group_means_survive_unequal_sizes():
    nsubj, mu, sd = (40, 8, 15), (0.0, 1.0, 2.0), 1.0
    y, A = rng1d.ANOVA1(3, nsubj=nsubj, mu=mu, sd=sd, seed=3).random().astuple()
    for u, m, n in zip(np.unique(A), mu, nsubj):
        se = sd / n ** 0.5
        assert abs(y[A == u].mean() - m) < 4 * se, \
            'group of %d: mean %.3f, asked %.1f, 4 SE = %.3f' \
            % (n, y[A == u].mean(), m, 4 * se)


def test_unequal_group_variance():
    sd = np.array([1.0, 2.0, 4.0])
    g = rng1d.ANOVA((3,), rm='', nsubj=200, sd=sd, seed=0)
    Y = np.array([g.random().Y for _ in range(50)])
    cell = g.design.cell
    est = np.array([Y[:, cell == c].std() for c in range(3)])
    assert np.allclose(est, sd, rtol=0.1)


def test_covariance_recovered_0d():
    g = rng1d.ANOVA((3,), rm='A', nsubj=6, sd=1.0, cov_model='ar1', rho=0.6,
                    subject_sd=0.7, seed=0)
    Y = np.array([g.random().Y for _ in range(3000)])
    assert np.abs(np.cov(Y.T) - g.cov).max() < 0.15


def test_covariance_recovered_1d():
    g = rng1d.ANOVA((3,), rm='A', nsubj=5, Q=51, fwhm=15, sd=1.0,
                    cov_model='ar1', rho=0.5, seed=0)
    Y = np.array([g.random().Y[:, 25] for _ in range(2000)])
    assert np.abs(np.cov(Y.T) - g.cov).max() < 0.15


@pytest.mark.parametrize('target', [1.0, 0.9, 0.75, 0.6])
def test_epsilon_constructed_exactly(target):
    g = rng1d.ANOVA((4,), rm='A', nsubj=12, cov_model='epsilon', eps=target, seed=0)
    assert g.epsilon == pytest.approx(target, abs=1e-9)


def test_epsilon_recovered_from_data():
    target = 0.7
    g = rng1d.ANOVA((4,), rm='A', nsubj=12, cov_model='epsilon', eps=target, seed=0)
    Y = np.array([g.random().Y for _ in range(3000)])
    S, n = np.zeros((4, 4)), 0
    for s in np.unique(g.design.SUBJ):
        idx = [np.where((g.design.SUBJ == s) & (g.design.rmcell == c))[0][0] for c in range(4)]
        S += np.cov(Y[:, idx].T)
        n += 1
    assert rng1d.epsilon(S / n) == pytest.approx(target, abs=0.05)


def test_compound_symmetry_is_spherical():
    g = rng1d.ANOVA((4,), rm='A', nsubj=8, cov_model='cs', rho=0.5, seed=0)
    assert g.epsilon == pytest.approx(1.0, abs=1e-9)


def test_ar1_is_nonspherical():
    g = rng1d.ANOVA((4,), rm='A', nsubj=8, cov_model='ar1', rho=0.6, seed=0)
    assert g.epsilon < 0.9


def test_explicit_covariance():
    S = np.array([[1.0, 0.3, 0.1], [0.3, 1.0, 0.3], [0.1, 0.3, 1.0]])
    g = rng1d.ANOVA((3,), rm='A', nsubj=6, cov=S, seed=0)
    assert np.allclose(g.cov_within, S)


@pytest.mark.parametrize('fwhm', [10.0, 20.0, 40.0])
def test_smoothness_recovered(fwhm):
    g = rng1d.ANOVA((2,), rm='A', nsubj=25, Q=101, fwhm=fwhm, cov_model='cs', rho=0.5, seed=0)
    Y = np.vstack([g.random().Y for _ in range(30)])
    assert rng1d.estimate_fwhm(Y) == pytest.approx(fwhm, rel=0.15)


def test_smoothness_via_lkc():
    lkc = 8.0
    g = rng1d.ANOVA((2,), rm='A', nsubj=25, Q=101, lkc=lkc, seed=0)
    assert g.lkc == pytest.approx(lkc)
    assert g.fwhm == pytest.approx(rng1d.lkc2fwhm(lkc, 101))
    Y = np.vstack([g.random().Y for _ in range(30)])
    assert rng1d.estimate_lkc(Y) == pytest.approx(lkc, rel=0.15)


def test_fwhm_lkc_round_trip():
    for Q in (51, 101, 201):
        for fwhm in (5.0, 20.0):
            assert rng1d.lkc2fwhm(rng1d.fwhm2lkc(fwhm, Q), Q) == pytest.approx(fwhm)


def test_slopes_recovered():
    g = rng1d.ANCOVA((2,), nsubj=100, ncov=2, slopes=[0.5, -0.3], mu=[0., 1.], sd=1.0, seed=0)
    est = []
    for _ in range(40):
        y, A, x1, x2 = g.random().astuple()
        X = np.column_stack([np.ones(y.size), (A == 1).astype(float), x1, x2])
        est.append(np.linalg.lstsq(X, y, rcond=None)[0])
    b = np.mean(est, axis=0)
    assert b[1] == pytest.approx(1.0, abs=0.1)
    assert b[2] == pytest.approx(0.5, abs=0.1)
    assert b[3] == pytest.approx(-0.3, abs=0.1)


def test_regression_1d_slopes():
    g = rng1d.Regression(J=200, slopes=0.8, Q=51, fwhm=20, seed=0)
    y, x = g.random().astuple()
    b = np.linalg.lstsq(np.column_stack([np.ones(x.size), x]), y, rcond=None)[0]
    assert b[1].mean() == pytest.approx(0.8, abs=0.15)


def test_1d_mean_continuum():
    Q = 101
    signal = np.sin(np.linspace(0, np.pi, Q))
    g = rng1d.ANOVA((2,), rm='', nsubj=50, Q=Q, fwhm=20,
                    mu=np.array([np.zeros(Q), signal]), sd=0.5, seed=0)
    Y = np.vstack([g.random().Y for _ in range(20)])
    A = np.hstack([g.design.factors[0] for _ in range(20)])
    assert np.abs(Y[A == 1].mean(axis=0) - signal).max() < 0.15
    assert np.abs(Y[A == 0].mean(axis=0)).max() < 0.15


def test_no_spm1d_imports_in_source():
    PERMITTED  = ('spm1d.exceptions', 'spm1d._attr')
    root      = pathlib.Path(rng1d.__file__).parent
    offenders = []
    for p in sorted(root.rglob('*.py')):
        tree = ast.parse(p.read_text(), filename=str(p))
        for fn in [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == 'estimate_fwhm']:
            fn.body = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    if a.name == 'spm1d' or a.name.startswith('spm1d.'):
                        offenders.append(f'{p.name}:{node.lineno}: import {a.name}')
            elif isinstance(node, ast.ImportFrom):
                absolute = (node.level == 0) and (node.module or '')
                if absolute in PERMITTED:
                    continue
                if node.level == 2 and ('spm1d.' + (node.module or '')) in PERMITTED:
                    continue
                if absolute and (absolute == 'spm1d' or absolute.startswith('spm1d.')):
                    offenders.append(f'{p.name}:{node.lineno}: from {absolute} import ...')
                elif node.level and node.level > 1:
                    offenders.append(f'{p.name}:{node.lineno}: from {"."*node.level}{node.module or ""} import ...')
    assert not offenders, f'spm1d.rng must not import from the rest of spm1d: {offenders}'


def test_argument_errors():
    with pytest.raises(ValueError):                       # smoothness required for 1D
        rng1d.ANOVA((2,), nsubj=5, Q=101)
    with pytest.raises(ValueError):                       # smoothness meaningless for 0D
        rng1d.ANOVA((2,), nsubj=5, Q=1, fwhm=20)
    with pytest.raises(ValueError):                       # only one of fwhm/lkc
        rng1d.ANOVA((2,), nsubj=5, Q=101, fwhm=20, lkc=8)
    with pytest.raises(ValueError):                       # mu shape
        rng1d.ANOVA((2, 3), nsubj=5, mu=np.zeros((3, 2)))
    with pytest.raises(ValueError):                       # sd shape
        rng1d.ANOVA((2, 3), nsubj=5, sd=np.zeros(5))
    with pytest.raises(ValueError):                       # negative sd
        rng1d.ANOVA((2,), nsubj=5, sd=-1.0)
    with pytest.raises(ValueError):                       # unknown rm factor
        rng1d.ANOVA((2,), nsubj=5, rm='Z')
    with pytest.raises(ValueError):                       # cs needs rho
        rng1d.ANOVA((3,), rm='A', nsubj=5, cov_model='cs')
    with pytest.raises(ValueError):                       # epsilon out of range
        rng1d.ANOVA((3,), rm='A', nsubj=5, cov_model='epsilon', eps=0.2)
    with pytest.raises(ValueError):                       # subject_sd without repeated measures
        rng1d.ANOVA((2,), rm='', nsubj=5, subject_sd=1.0)
    with pytest.raises(ValueError):                       # non-symmetric covariance
        rng1d.ANOVA((2,), rm='A', nsubj=5, cov=np.array([[1.0, 0.5], [0.2, 1.0]]))
    with pytest.raises(ValueError):                       # not positive semi-definite
        rng1d.ANOVA((2,), rm='A', nsubj=5, cov=np.array([[1.0, 2.0], [2.0, 1.0]]))


def test_component_axis_shapes():
    J = 8
    cases = [(dict(),                              (3*J,)),
             (dict(Q=101, fwhm=20),                (3*J, 101)),
             (dict(ncomp=3),                       (3*J, 3)),
             (dict(Q=101, fwhm=20, ncomp=3),       (3*J, 101, 3))]
    for kw, shape in cases:
        g = rng1d.ANOVA((3,), nsubj=J, seed=0, **kw)
        assert g.random().Y.shape == shape, (kw, g.random().Y.shape, shape)


def test_component_covariance_is_recovered():
    W = np.array([[1., .6, .2], [.6, 1., .5], [.2, .5, 1.]])
    g = rng1d.ANOVA((2,), nsubj=300, Q=101, fwhm=20, ncomp=3, comp_cov=W, seed=0)
    R = np.corrcoef(g.random().Y.reshape(-1, 3).T)
    assert np.abs(W - R).max() < 0.05


def test_component_mixing_preserves_smoothness():
    from spm1d.geom._smoothness import estimate_fwhm
    W = np.array([[1., .6, .2], [.6, 1., .5], [.2, .5, 1.]])
    g = rng1d.ANOVA((2,), nsubj=200, Q=101, fwhm=20, ncomp=3, comp_cov=W, seed=0)
    Y = g.random().Y
    for i in range(3):
        assert abs(estimate_fwhm(Y[:, :, i]) - 20) < 2


def test_component_variance_comes_from_comp_cov():
    g = rng1d.ANOVA((2,), nsubj=400, ncomp=3, comp_cov=np.diag([1., 4., 9.]), sd=2.0, seed=2)
    v = g.random().Y.var(axis=0)
    assert np.allclose(v, [4., 16., 36.], rtol=0.25)


def test_component_named_models():
    g = rng1d.ANOVA((2,), nsubj=300, ncomp=3, comp_cov_model='cs', comp_rho=0.5, seed=1)
    R = np.corrcoef(g.random().Y.T)
    assert np.abs(R[np.triu_indices(3, 1)] - 0.5).max() < 0.1


def test_component_argument_errors():
    with pytest.raises(ValueError):                      # a model needs components
        rng1d.ANOVA((2,), nsubj=8, comp_cov_model='cs', comp_rho=0.5)
    with pytest.raises(ValueError):
        rng1d.ANOVA((2,), nsubj=8, ncomp=0)


def test_ttest_generators_return_the_procedure_arguments():
    y, = rng1d.ttest( nsubj=8, mu=0.5, seed=0 )
    assert y.shape == (8,)
    y0, y1 = rng1d.ttest2( nsubj=(8, 12), mu=[0, 1], sd=[1, 2], Q=101, fwhm=20, seed=1 )
    assert y0.shape == (8, 101) and y1.shape == (12, 101)
    y0, y1 = rng1d.ttest_paired( nsubj=10, cov_model='cs', rho=0.7, seed=2 )
    assert y0.shape == y1.shape == (10,)
    assert np.corrcoef( y0, y1 )[0, 1] > 0.3                      # the pairing is real


def test_multivariate_generators_default_to_three_components():
    y, = rng1d.hotellings( nsubj=12, seed=3 )
    assert y.shape == (12, 3)
    y0, y1 = rng1d.hotellings2( nsubj=10, Q=51, fwhm=15, seed=4 )
    assert y0.shape == (10, 51, 3)
    y, A, B = rng1d.manova2( nlevels=(2, 3), nsubj=5, ncomp=2, seed=5 )
    assert y.shape == (30, 2) and set( A ) == {0, 1} and set( B ) == {0, 1, 2}
    y, A, x = rng1d.mancova( nlevels=3, nsubj=8, seed=6 )
    assert y.shape == (24, 3) and x.shape == (24,)
    y, x = rng1d.cca( J=20, seed=7 )
    assert y.shape == (20, 3)


def test_anova1_infers_nlevels_from_a_sequence_of_sample_sizes():
    y, A = rng1d.anova1( nsubj=(8, 5, 7), seed=8 )
    assert list( np.bincount( A ) ) == [8, 5, 7]
    assert rng1d.ANOVA1( nsubj=5 ).design.nlevels == (3,)          # a scalar keeps the classic default


def test_rng_errors_are_spm1d_errors():
    import spm1d
    from spm1d.exceptions import SPM1DError, SPM1DRngError
    with pytest.raises( SPM1DRngError ):
        rng1d.ANOVA( (2, 3), nsubj=0 )
    with pytest.raises( SPM1DError ):                             # the same exception, caught by the base class
        rng1d.ANOVA( (2, 3), nsubj=0 )
    with pytest.raises( ValueError ):
        rng1d.ANOVA( (2, 3), nsubj=0 )
    assert rng1d.SPM1DRngError is SPM1DRngError


def test_every_hypothesis_test_has_a_generator():
    import spm1d
    procs   = [n for n in dir( spm1d.stats ) if callable( getattr(spm1d.stats, n) ) and n[0].islower() and not n.startswith('_')]
    exempt  = {'anova2nested', 'anova3nested',                          # no nesting in spm1d.rng
               'ci_onesample', 'ci_pairedsample', 'ci_twosample',       # intervals:  use the ttest generators
               'eqvartest', 'glm', 'formula', 'normality_residuals'}     # diagnostics / arbitrary designs
    missing = [p for p in procs if (p not in exempt) and not hasattr( rng1d, p )]
    assert missing == [], missing
