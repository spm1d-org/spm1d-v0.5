
'''
Tolerance helper for values printed with a fixed number of decimals.
'''

import pytest


def n_digits_abs_tol(z):
    n = len( str(z).split('.')[-1] )
    return 10**-n


approx_ndigits = lambda x: pytest.approx(x, abs=n_digits_abs_tol(x))
