'''
Every dataset in the corpus through v0.5.
'''

import warnings

import pytest

import jikudata as jd
import spm1d


SORTED_ROWS = {'MASS_Crabs', 'MASS_CrabsTwoWay', 'Nlme_Oxide'}


def _datasets():
    out = []
    for d in jd.datasets.iter_all():
        p = getattr(d, 'params', None)
        if (p is not None) and getattr(d, '_autotest', False):
            out.append(d.name)
    return sorted(out)


def _get(name):
    for d in jd.datasets.iter_all():
        if d.name == name:
            return d
    raise LookupError(name)


ALL = _datasets()


def test_the_corpus_is_all_covered():
    names = {_get(n).params.testname  for n in ALL}
    assert len(ALL) >= 108
    assert len(names) >= 21


@pytest.mark.parametrize('name', ALL)
def test_dataset(name):
    d = _get(name)
    with warnings.catch_warnings():
        if name in SORTED_ROWS:
            warnings.simplefilter('ignore', spm1d.exceptions.SPM1DDimensionWarning)
        d.runtest(verbose=False, spm1d_version=5)

