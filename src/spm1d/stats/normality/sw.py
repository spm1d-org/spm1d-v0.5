
'''
Deprecated Shapiro-Wilk module to be removed in v0.6.
'''

# Copyright (C) 2026  Todd Pataky

import warnings as _warnings
from ... exceptions import SPM1DDeprecationWarning as _SPM1DDeprecationWarning


__all__ = ['residuals']


def _residuals(y):
    from ... util._normality import sw as _sw
    return _sw.residuals(y)


def residuals(y):
    '''
    Deprecated. To be removed in v0.6. Use the ``test_normality`` result method
    instead.
    '''
    _warnings.warn( '"spm1d.stats.normality.sw.residuals" is deprecated and will be removed from '
                    'spm1d.stats in spm1d 0.6. Please use the "spm.test_normality" method.',
                    _SPM1DDeprecationWarning, stacklevel=2 )
    return _residuals(y)
