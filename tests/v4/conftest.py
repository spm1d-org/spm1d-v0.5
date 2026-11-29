

'''
Warnings allowed in v0.4 comparisons.
'''

import warnings

import pytest


EXPECTED = ('spm1d.v4 check: changing',)


@pytest.fixture(autouse=True)
def only_expected_warnings():
    from spm1d.exceptions import SPM1DDeprecationWarning
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        yield
    unexpected = [w for w in caught
                  if not issubclass(w.category, SPM1DDeprecationWarning)
                  and not any(e in str(w.message) for e in EXPECTED)]
    assert not unexpected, [f'{w.category.__name__}: {w.message}' for w in unexpected]
