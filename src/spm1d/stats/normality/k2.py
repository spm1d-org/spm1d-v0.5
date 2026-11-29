
'''
Deprecated v0.4 K2 normality module to be removed in v0.6.
'''

# Copyright (C) 2026  Todd Pataky

import warnings as _warnings
from ... exceptions import SPM1DDeprecationWarning as _SPM1DDeprecationWarning


__all__ = ['residuals']


def residuals(r):
    '''
    Deprecated. To be removed in v0.6. Use the ``test_normality`` result method
    instead.
    '''
    from . import _v04_deprecation, _residuals_k2
    _warnings.warn( _v04_deprecation('spm1d.stats.normality.k2.residuals'), _SPM1DDeprecationWarning, stacklevel=2 )
    return _residuals_k2( r )
