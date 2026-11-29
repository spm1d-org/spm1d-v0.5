'''
Field-level threshold for the K2 normality statistic.
'''

import numpy as np
import pytest
import rft1d

import spm1d
from spm1d.exceptions import SPM1DError
from spm1d.stats._diag import ec


Q = 101


def resels(fwhm, Q=Q):
    '''(R0, R1) for a whole, unbroken field.'''
    return 1.0, (Q - 1) / fwhm


def test_the_table_is_installed_and_shaped():
    d = ec._table()
    assert d['h'].shape == (d['J'].size, d['u'].size)
    assert d['J'][0] >= 8                      # k2 refuses fewer than 8
    assert np.all(np.diff(d['J']) > 0)
    assert np.all(np.diff(d['u']) > 0)
    assert np.all(d['nfields'] > 0)


def test_the_table_carries_both_planes():
    d = ec._table()
    assert d['rho0'].shape == d['h'].shape
    assert np.all(d['nsamples0'] > 0)
    assert np.all(d['rho0'] >= 0) and np.all(d['rho0'] <= 1)


def test_both_densities_decrease_with_level():
    u = ec._table()['u']
    assert np.all(np.diff(ec.ec_density(16, u)) <= 1e-12)
    assert np.all(np.diff(ec.point_sf(16, u))   <= 1e-12)


def test_resel_counts_must_be_a_pair():
    with pytest.raises(SPM1DError, match='resel'):
        ec.isf(0.05, 16, 5.0)


def test_above_the_table_the_top_row_is_held():
    d    = ec._table()
    top  = float(d['J'][-1])
    assert ec.isf(0.05, top, resels(20.)) == pytest.approx(
           ec.isf(0.05, 10*top, resels(20.)))


def test_interpolation_is_between_its_neighbours():
    d = ec._table()
    a, b = float(d['J'][2]), float(d['J'][3])
    mid  = ec.isf(0.05, 0.5*(a+b), resels(20.))
    lo, hi = sorted([ec.isf(0.05, a, resels(20.)),
                     ec.isf(0.05, b, resels(20.))])
    assert lo - 1e-9 <= mid <= hi + 1e-9


def test_the_point_term_raises_the_threshold():
    with_r0    = ec.isf(0.05, 16, (1.0, 5.0))
    without_r0 = ec.isf(0.05, 16, (0.0, 5.0))
    assert with_r0 > without_r0


def test_the_point_term_matters_most_when_there_are_few_resels():
    def gap(R1):
        a = ec.isf(0.05, 16, (1.0, R1))
        b = ec.isf(0.05, 16, (0.0, R1))
        return a - b
    assert gap(2.5) > gap(10.0) > gap(40.0) >= 0


def test_the_point_term_is_the_0d_survival_function():
    from spm1d.stats._diag.normality import k2_fields
    J, u = 16, 11.0
    rng  = np.random.default_rng(0)
    k    = k2_fields( rng.standard_normal((J, 200000)) )[0]
    assert float(ec.point_sf(J, u)) == pytest.approx((k > u).mean(), abs=2e-3)


def test_the_threshold_rises_as_the_field_gets_rougher():
    zc = [ec.isf(0.05, 16, resels(f))  for f in (40., 20., 10., 5.)]
    assert np.all(np.diff(zc) > 0)


def test_the_threshold_rises_as_alpha_falls():
    zc = [ec.isf(a, 16, resels(20.))  for a in (0.10, 0.05, 0.01)]
    assert np.all(np.diff(zc) > 0)


def test_sf_and_isf_agree():
    for fwhm in (10., 20., 40.):
        zc = ec.isf(0.05, 16, resels(fwhm))
        assert ec.sf(zc, 16, resels(fwhm)) == pytest.approx(0.05, abs=2e-3)


def test_the_public_route_uses_the_k2_threshold():
    np.random.seed(0)
    y = rft1d.randn1d(16, Q, 20., pad=True)
    y = y - y.mean(axis=0)
    spm = spm1d.stats._diag.normality.residuals(y)
    assert spm._isnormality
    r = spm.inference(0.05)
    assert float(np.ravel(r.zc)[0]) == pytest.approx(
        ec.isf(0.05, 16, spm._sm.resels), abs=1e-6)


def test_0d_is_untouched():
    rng = np.random.default_rng(0)
    spm = spm1d.stats._diag.normality.residuals(rng.standard_normal(20))
    assert not getattr(spm, '_isnormality', False)
    assert spm.inference(0.05).zc > 0


def test_cluster_and_set_level_are_declined_rather_than_guessed():
    np.random.seed(2)
    y = rft1d.randn1d(24, Q, 20., pad=True)
    y[:, 40:60] = y[:, 40:60] ** 2
    r = spm1d.stats._diag.normality.residuals(y).inference(0.05)
    assert r.h0reject and len(r.clusters) > 0
    assert r.p_set is None
    for c in r.clusters:
        assert 0 <= c.p <= 1


def test_the_cluster_p_follows_the_peak_not_the_threshold():
    np.random.seed(2)
    y = rft1d.randn1d(24, Q, 20., pad=True)
    y[:, 40:60] = y[:, 40:60] ** 2
    r = spm1d.stats._diag.normality.residuals(y).inference(0.05)
    assert len(r.clusters) > 0
    tallest = max(r.clusters, key=lambda c: float(c.max))
    assert float(tallest.p) == pytest.approx(float(r.p_zmax))
    assert float(tallest.p) != pytest.approx(0.05), \
        'every cluster reporting alpha is the defect this test exists for'


@pytest.mark.parametrize('J,fwhm', [(12, 20.), (16, 10.), (24, 30.)])
def test_the_false_rejection_rate_is_near_nominal(J, fwhm):
    n = 200
    k = 0
    for seed in range(n):
        np.random.seed(seed)
        y = rft1d.randn1d(J, Q, fwhm, pad=True)
        y = y - y.mean(axis=0)
        k += bool(spm1d.stats._diag.normality.residuals(y).inference(0.05).h0reject)
    assert k / n < 0.12
