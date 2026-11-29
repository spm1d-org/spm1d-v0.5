'''
Test whether warnings are correctly raised (or not raised)
depending on input args / kwargs
'''


import pytest
import warnings
import numpy as np
import spm1d
from spm1d.exceptions import SPM1DDeprecationWarning


def _run_p_attr():
    y   = np.random.randn(8,101)
    ti  = spm1d.stats.ttest(y, 0).inference(0.05, method='rft', dirn=1, circular=False)
    x   = ti.p

def _run_zstar():
    y   = np.random.randn(8,101)
    ti  = spm1d.stats.ttest(y, 0).inference(0.05, method='rft', dirn=1, circular=False)
    x   = ti.zstar


def _run_ci_zstar():
    y   = np.random.randn(8)
    ci  = spm1d.stats.ci_onesample(y, 0.05)
    x   = ci.zstar

def _run_ci_hstar():
    y   = np.random.randn(8)
    ci  = spm1d.stats.ci_onesample(y, 0.05)
    x   = ci.hstar

def _run_ci_get_hstar():
    y   = np.random.randn(8)
    ci  = spm1d.stats.ci_onesample(y, 0.05)
    x   = ci.hstar


def test_warnings():
    fns = [_run_p_attr, _run_zstar, _run_ci_zstar, _run_ci_hstar, _run_ci_get_hstar]
    for fn in fns:
        with pytest.deprecated_call():
            spm1d.settings.enable_warnings( True )
            fn()
        with pytest.warns() as w:
            spm1d.settings.enable_warnings( True )
            fn()
            assert len(w) == 1
            assert w[0].category == SPM1DDeprecationWarning
        try:
            with warnings.catch_warnings(record=True) as w:
                spm1d.settings.enable_warnings( False )
                fn()
                assert len(w)==0
        finally:
            spm1d.settings.enable_warnings( True )


