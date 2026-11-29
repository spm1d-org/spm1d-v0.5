'''
The eqvartest procedure.
'''

import numpy as np
import pytest

import spm1d


def _data(J0=12, J1=12, sd1=2.0, Q=101, fwhm=20.0, seed=0):
    rft1d = pytest.importorskip('rft1d')
    np.random.seed(seed)
    return (1.0 * rft1d.randn1d(J0, Q, fwhm, pad=True),
            sd1 * rft1d.randn1d(J1, Q, fwhm, pad=True))


def _v04(y0, y1, alt='unequal', alpha=0.05, withBonf=True):
    '''v0.4 eqvartest arithmetic.'''
    import rft1d
    from spm1d.geom import estimate_fwhm
    J0, J1 = y0.shape[0], y1.shape[0]
    s0, s1 = y0.var(axis=0, ddof=1), y1.var(axis=0, ddof=1)
    if alt.upper() == 'UNEQUAL':
        ss = np.vstack([s0, s1])
        f  = ss.max(axis=0) / ss.min(axis=0)
    else:
        f  = s0 / s1
    r    = np.vstack([y0 - y0.mean(axis=0), y1 - y1.mean(axis=0)])
    w    = estimate_fwhm(r)
    p    = alpha / 2 if (alt.upper() == 'UNEQUAL') else alpha
    return f, rft1d.f.isf(p, (J0-1, J1-1), y0.shape[1], w, withBonf=withBonf)


def test_it_reads_like_every_other_procedure():
    y0, y1 = _data()
    spm    = spm1d.stats.eqvartest(y0, y1)
    assert spm.STAT == 'F' and spm.dim == 1
    assert hasattr(spm, 'z') and hasattr(spm, 'df') and hasattr(spm, 'fwhm')
    spmi   = spm.inference(0.05)
    for a in ('zc', 'h0reject', 'p_zmax', 'clusters', 'p_point', 'alpha', 'df'):
        assert hasattr(spmi, a), a


def test_alpha_defaults_to_005():
    y0, y1 = _data()
    a = spm1d.stats.eqvartest(y0, y1).inference()
    b = spm1d.stats.eqvartest(y0, y1).inference(0.05)
    assert float(a.zc) == pytest.approx(float(b.zc))


def test_alt_selects_the_statistic_so_it_belongs_at_fit_time():
    y0, y1 = _data()
    a = spm1d.stats.eqvartest(y0, y1, alt='unequal').z
    b = spm1d.stats.eqvartest(y0, y1, alt='greater').z
    assert not np.allclose(a, b)
    import inspect
    par = inspect.signature(spm1d.stats.eqvartest(y0, y1).inference).parameters
    assert 'alt' not in par
    assert set(par) == {'alpha', 'withBonf'}


@pytest.mark.parametrize('alt', ['unequal', 'greater'])
def test_the_statistic_is_unchanged(alt):
    y0, y1 = _data()
    z, _   = _v04(y0, y1, alt=alt)
    assert np.array_equal(np.asarray(spm1d.stats.eqvartest(y0, y1, alt=alt).z,
                                     dtype=float), z)


@pytest.mark.parametrize('alt', ['unequal', 'greater'])
@pytest.mark.parametrize('alpha', [0.05, 0.01])
def test_the_critical_height_is_unchanged(alt, alpha):
    y0, y1 = _data()
    _, zc  = _v04(y0, y1, alt=alt, alpha=alpha)
    got    = spm1d.stats.eqvartest(y0, y1, alt=alt).inference(alpha).zc
    assert float(got) == pytest.approx(zc, rel=0, abs=1e-12)


def test_the_two_sided_threshold_is_the_one_sided_one_at_half_alpha():
    y0, y1 = _data()
    two    = spm1d.stats.eqvartest(y0, y1, alt='unequal').inference(0.05).zc
    one    = spm1d.stats.eqvartest(y0, y1, alt='greater').inference(0.025).zc
    assert float(two) == pytest.approx(float(one))


def test_set_level_is_declined_and_clusters_carry_a_height_p():
    y0, y1 = _data(sd1=3.0)
    r      = spm1d.stats.eqvartest(y0, y1).inference(0.05)
    assert r.p_set is None
    assert len(r.clusters) > 0
    for c in r.clusters:
        assert 0 <= float(c.p) <= 1


def test_the_cluster_p_follows_the_peak_not_the_threshold():
    y0, y1 = _data(sd1=2.0)
    r      = spm1d.stats.eqvartest(y0, y1).inference(0.05)
    assert len(r.clusters) >= 2, 'this test needs more than one cluster'
    ps     = [float(c.p)  for c in r.clusters]
    assert len(set(ps)) == len(ps), 'clusters share a p: %s' % ps
    assert not all(p == pytest.approx(0.05)  for p in ps)
    tallest = max(r.clusters, key=lambda c: float(c.max))
    assert float(tallest.p) == pytest.approx(float(r.p_zmax))
    order = sorted(r.clusters, key=lambda c: float(c.max))
    assert [float(c.p) for c in order] == sorted([float(c.p) for c in order],
                                                 reverse=True)


def test_0d_is_refused_rather_than_approximated():
    y0, y1 = _data()
    with pytest.raises(NotImplementedError, match='1D'):
        spm1d.stats.eqvartest(y0[:, 0], y1[:, 0])


def test_unequal_sample_sizes_are_refused_two_sided_and_allowed_one_sided():
    y0, y1 = _data(J1=8)
    with pytest.raises(NotImplementedError, match='equal sample sizes'):
        spm1d.stats.eqvartest(y0, y1)
    r = spm1d.stats.eqvartest(y0, y1, alt='greater').inference(0.05)
    assert float(r.zc) > 0


def test_a_variance_difference_is_detected_and_equal_variance_is_not():
    y0, y1 = _data(sd1=3.0)
    assert spm1d.stats.eqvartest(y0, y1).inference(0.05).h0reject
    y0, y1 = _data(sd1=1.0, seed=3)
    assert not spm1d.stats.eqvartest(y0, y1).inference(0.05).h0reject


def test_the_threshold_uses_v05s_smoothness_estimator():
    rft1d = pytest.importorskip('rft1d')
    from spm1d.geom import estimate_fwhm
    y0, y1 = _data()
    spm    = spm1d.stats.eqvartest(y0, y1)
    r      = np.vstack([y0 - y0.mean(axis=0), y1 - y1.mean(axis=0)])
    assert spm.fwhm == pytest.approx(estimate_fwhm(r))
    assert not np.isclose(spm.fwhm, rft1d.geom.estimate_fwhm(r))
