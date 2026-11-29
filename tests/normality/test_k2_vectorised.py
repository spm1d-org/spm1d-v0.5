'''
k2_fields against k2_single_node.
'''

import numpy as np
import pytest

from spm1d.stats._diag.normality import k2_fields, k2_single_node


@pytest.mark.parametrize('J', [8, 9, 12, 16, 32, 64, 128])
@pytest.mark.parametrize('seed', range(3))
def test_matches_the_per_node_loop(J, seed):
    rng = np.random.default_rng(seed)
    y   = rng.standard_normal((J, 101))
    got = k2_fields(y)
    exp = np.array([k2_single_node(c)  for c in y.T]).T
    for a, b, name in zip(got, exp, ('k2', 'z1', 'z2')):
        assert np.allclose(a, b, rtol=1e-10, atol=1e-10), name


def test_matches_on_non_normal_data():
    rng = np.random.default_rng(7)
    y   = rng.exponential(size=(24, 61)) ** 2
    got = k2_fields(y)
    exp = np.array([k2_single_node(c)  for c in y.T]).T
    for a, b, name in zip(got, exp, ('k2', 'z1', 'z2')):
        assert np.allclose(a, b, rtol=1e-10, atol=1e-10), name


def test_k2_is_the_sum_of_the_two_squared_components():
    rng = np.random.default_rng(0)
    k2, z1, z2 = k2_fields(rng.standard_normal((20, 51)))
    assert np.allclose(k2, z1**2 + z2**2)


def test_the_public_route_uses_it():
    import spm1d
    rng = np.random.default_rng(3)
    y   = rng.standard_normal((16, 41))
    spm = spm1d.stats._diag.normality.residuals(y)
    k2, z1, z2 = k2_fields(y)
    assert np.allclose(spm.z, k2)
    assert np.allclose(spm.skewness, z1)
    assert np.allclose(spm.kurtosis, z2)
